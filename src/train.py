import os
import csv
import json
import argparse
import sys
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import random, numpy as np
import math

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.models.captioner import Captioner
from src.models.lstm_attention import LSTM_Attention
from src.models.lstm_baseline import LSTM_Baseline
from src.models.cnn import CNNEncoder
from src.vocab import Vocabulary
from src.dataset import PreExtractedFeatureDataset, CocoCaptionDataset, get_dataloader, get_eval_dataloader
from src.utils import EarlyStopping, save_checkpoint, plot_loss_curves, load_merged_config
from src.inference import evaluate_model


def _save_train_progress(
    ckpt_dir: str,
    step_history: List[Dict[str, Any]],
    epoch_history: List[Dict[str, Any]],
    log_interval: int
) -> None:
    """Lưu lịch sử huấn luyện theo step (mỗi log_interval bước) và theo epoch ra JSON/CSV."""
    os.makedirs(ckpt_dir, exist_ok=True)
    progress_path = os.path.join(ckpt_dir, "train_progress.json")
    with open(progress_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "log_interval": log_interval,
                "steps": step_history,
                "epochs": epoch_history,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    steps_csv = os.path.join(ckpt_dir, "train_steps.csv")
    with open(steps_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["global_step", "epoch", "step_in_epoch", "step_loss", "avg_loss_interval"]
        )
        writer.writeheader()
        writer.writerows(step_history)

    epochs_csv = os.path.join(ckpt_dir, "train_epochs.csv")
    with open(epochs_csv, "w", encoding="utf-8", newline="") as f:
        fieldnames = ["epoch", "train_loss", "BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4", "CIDEr", "ROUGE-L"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in epoch_history:
            m = row.get("val_metrics", {})
            writer.writerow({
                "epoch": row["epoch"],
                "train_loss": row["train_loss"],
                "BLEU-1": m.get("BLEU-1", 0.0),
                "BLEU-2": m.get("BLEU-2", 0.0),
                "BLEU-3": m.get("BLEU-3", 0.0),
                "BLEU-4": m.get("BLEU-4", 0.0),
                "CIDEr": m.get("CIDEr", 0.0),
                "ROUGE-L": m.get("ROUGE-L", 0.0),
            })


# Hàm huấn luyện một epoch
def train_one_epoch(
    model: Captioner,
    loader: torch.utils.data.DataLoader,
    criterion: nn.CrossEntropyLoss,
    optimizer: optim.Optimizer,
    vocab_size: int,
    grad_clip: float,
    device: str,
    epoch_idx: int,
    total_epochs: int,
    alpha_c: float = 1.0,
    pad_idx: int = 0,
    global_step: int = 0,
    log_interval: int = 200,
    step_history: Optional[List[Dict[str, Any]]] = None,
    interval_state: Optional[Dict[str, float]] = None,
    scheduler: Optional[torch.optim.lr_scheduler.LRScheduler] = None
) -> Tuple[float, int]:
    model.train()
    running_loss = 0.0
    if interval_state is None:
        interval_state = {"loss_sum": 0.0, "count": 0}
    pbar = tqdm(loader, desc=f"Epoch {epoch_idx:02d}/{total_epochs} [Train]")
    
    for step_idx, (features_or_imgs, captions, lengths) in enumerate(pbar, start=1):
        features_or_imgs = features_or_imgs.to(device)
        captions = captions.to(device)
        
        optimizer.zero_grad()
        
        logits, alphas = model(features_or_imgs, captions, lengths)
        
        targets = captions[:, 1:]
        
        ce_loss = criterion(logits.reshape(-1, vocab_size), targets.reshape(-1))
        
        if alphas is not None and alpha_c > 0:
            mask = (targets != pad_idx).unsqueeze(2).float()
            masked_alphas = alphas * mask
            att_sum_over_time = masked_alphas.sum(dim=1)
            
            att_reg_loss = ((1.0 - att_sum_over_time) ** 2).mean()
            
            loss = ce_loss + alpha_c * att_reg_loss
        else:
            loss = ce_loss
        
        loss.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
        optimizer.step()
        if scheduler:
            scheduler.step()

        loss_val = float(loss.item())
        running_loss += loss_val
        global_step += 1
        interval_state["loss_sum"] += loss_val
        interval_state["count"] += 1

        if log_interval > 0 and global_step % log_interval == 0:
            avg_interval_loss = interval_state["loss_sum"] / max(1, int(interval_state["count"]))
            if step_history is not None:
                step_history.append({
                    "global_step": global_step,
                    "epoch": epoch_idx,
                    "step_in_epoch": step_idx,
                    "step_loss": round(loss_val, 4),
                    "avg_loss_interval": round(avg_interval_loss, 4),
                })
            tqdm.write(
                f"[Step {global_step:05d}] Epoch {epoch_idx:02d} ({step_idx}/{len(loader)}) | "
                f"Step Loss: {loss_val:.4f} | Avg({log_interval} steps) Loss: {avg_interval_loss:.4f}"
            )
            interval_state["loss_sum"] = 0.0
            interval_state["count"] = 0

        pbar.set_postfix({"Loss": f"{loss_val:.4f}", "Step": global_step})
        
    return running_loss / len(loader), global_step


# Hàm huấn luyện toàn bộ pipeline
def train_pipeline(
    config_path: str,
    log_interval: Optional[int] = None,
    dataset_config_path: Optional[str] = None,
) -> None:
    cfg = load_merged_config(config_path, dataset_config_path)

    seed = int(cfg.get("runtime", {}).get("seed", 42))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    vocab = Vocabulary.from_json(cfg["dataset"]["vocab_path"])
    vocab_size = len(vocab)
    pad_idx = vocab.stoi["<pad>"]
    
    features_file = cfg["dataset"].get("features_file")
    use_pre_extracted = features_file is not None and os.path.exists(features_file)
    image_dirs = cfg["dataset"].get("image_dirs")
    
    if use_pre_extracted:
        train_ds = PreExtractedFeatureDataset(
            features_path=features_file,
            json_path=cfg["dataset"]["train_json"],
            vocab=vocab,
            max_len=cfg["dataset"]["max_len"]
        )
        encoder = nn.Identity()
    else:
        backbone_name = cfg["model"]["encoder"].get(
            "name", cfg["model"]["encoder"].get("backbone", "resnet50")
        )
        if "clip" in backbone_name.lower():
            raise FileNotFoundError(
                "CLIP training requires pre-extracted image features. "
                "Run `python -m src.extract_features --dataset-config "
                "<dataset.yaml> --backbone clip` first."
            )
        train_ds = CocoCaptionDataset(
            json_path=cfg["dataset"]["train_json"],
            img_dir=cfg["dataset"]["image_dir"],
            vocab=vocab,
            max_len=cfg["dataset"]["max_len"],
            image_dirs=image_dirs,
        )
        encoder = CNNEncoder(
            backbone=backbone_name,
            pretrained=True
        )
        
    train_loader = get_dataloader(
        train_ds,
        pad_idx=pad_idx,
        batch_size=cfg["training"]["batch_size"],
        shuffle=True
    )
    
    val_loader = get_eval_dataloader(
        json_path=cfg["dataset"]["val_json"],
        vocab=vocab,
        img_dir=cfg["dataset"].get("image_dir"),
        features_path=features_file if use_pre_extracted else None,
        batch_size=cfg["training"]["batch_size"],
        image_dirs=image_dirs,
    )
    
    if "d_model" in cfg["model"]["decoder"]:
        from src.models.transformer_decoder import TransformerCaptionDecoder
        decoder = TransformerCaptionDecoder(
            vocab_size=vocab_size,
            pad_idx=pad_idx,
            encoder_dim=cfg["model"]["decoder"].get("encoder_dim", 2048),
            d_model=cfg["model"]["decoder"]["d_model"],
            nhead=cfg["model"]["decoder"]["nhead"],
            num_layers=cfg["model"]["decoder"].get("num_decoder_layers", 3),
            dim_feedforward=cfg["model"]["decoder"].get("dim_feedforward", 1024),
            dropout=cfg["model"]["decoder"].get("dropout", 0.2),
            use_spatial_pos=bool(cfg["model"]["decoder"].get("use_spatial_pos", False)),
            spatial_grid=tuple(cfg["model"]["encoder"].get("spatial_grid", (7, 7))),
        )
    elif cfg["model"]["decoder"].get("name") == "lstm_baseline":
        decoder = LSTM_Baseline(
            vocab_size=vocab_size,
            embed_dim=cfg["model"]["decoder"]["embed_dim"],
            encoder_dim=cfg["model"]["decoder"]["encoder_dim"],
            decoder_dim=cfg["model"]["decoder"]["hidden_dim"],
            dropout=cfg["model"]["decoder"]["dropout"]
        )
    else:
        decoder = LSTM_Attention(
            vocab_size=vocab_size,
            embed_dim=cfg["model"]["decoder"]["embed_dim"],
            encoder_dim=cfg["model"]["decoder"]["encoder_dim"],
            decoder_dim=cfg["model"]["decoder"]["hidden_dim"],
            attention_dim=cfg["model"]["decoder"]["attention_dim"],
            dropout=cfg["model"]["decoder"]["dropout"],
            use_spatial_pos=bool(cfg["model"]["decoder"].get("use_spatial_pos", False)),
            spatial_grid=tuple(cfg["model"]["encoder"].get("spatial_grid", (7, 7)))
        )
    
    model = Captioner(
        encoder=encoder,
        decoder=decoder,
        freeze_encoder=cfg["model"]["encoder"]["freeze"]
    ).to(device)
    
    label_smoothing = float(cfg["training"].get("label_smoothing", 0.0))
    criterion = nn.CrossEntropyLoss(ignore_index=pad_idx, label_smoothing=label_smoothing)

    weight_decay = float(cfg["training"].get("weight_decay", 0.0))
    optimizer = optim.AdamW(
        model.parameters(),
        lr=float(cfg["training"]["learning_rate"]),
        weight_decay=weight_decay
    )

    num_epochs = cfg["training"]["num_epochs"]
    scheduler_type = str(cfg["training"].get("scheduler", "none")).lower()
    scheduler = None
    if scheduler_type == "cosine":
        total_steps = max(1, num_epochs * len(train_loader))
        warmup_steps = int(float(cfg["training"].get("warmup_epochs", 1)) * len(train_loader))
        min_lr_ratio = float(cfg["training"].get("min_lr_ratio", 0.05))

        def lr_lambda(step: int) -> float:
            if warmup_steps > 0 and step < warmup_steps:
                return max(1e-3, float(step + 1) / float(warmup_steps))
            progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            progress = min(1.0, max(0.0, progress))
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

        scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)    
    es_cfg = cfg["training"]["early_stopping"]
    early_stopping = EarlyStopping(
        patience=es_cfg["patience"],
        min_delta=es_cfg["min_delta"],
        mode=es_cfg["mode"]
    )
    
    ckpt_dir = cfg["training"]["checkpoint_dir"]
    os.makedirs(ckpt_dir, exist_ok=True)
    
    grad_clip = float(cfg["training"].get("grad_clip", cfg["training"].get("max_grad_norm", 5.0)))
    alpha_c = float(cfg["training"].get("alpha_c", 1.0))
    if log_interval is None:
        log_interval = int(cfg["training"].get("log_interval", 200))

    global_step = 0
    step_history: List[Dict[str, Any]] = []
    epoch_history: List[Dict[str, Any]] = []
    interval_state: Dict[str, float] = {"loss_sum": 0.0, "count": 0}

    for epoch in range(1, num_epochs + 1):
        train_loss, global_step = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            vocab_size=vocab_size,
            grad_clip=grad_clip,
            device=device,
            epoch_idx=epoch,
            total_epochs=num_epochs,
            alpha_c=alpha_c,
            pad_idx=pad_idx,
            global_step=global_step,
            log_interval=log_interval,
            step_history=step_history,
            interval_state=interval_state,
            scheduler=scheduler
        )
        
        val_metrics = evaluate_model(model, val_loader, vocab, method="greedy", device=device)
        tracked_metric = val_metrics.get(es_cfg["metric"], 0.0)
        
        print(
            f"Epoch {epoch:02d} | Train Loss: {train_loss:.4f} | "
            f"Val CIDEr: {val_metrics.get('CIDEr', 0.0):.2f} | "
            f"Val BLEU-4: {val_metrics.get('BLEU-4', 0.0):.2f}"
        )

        epoch_history.append({
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "val_metrics": val_metrics,
        })
        _save_train_progress(ckpt_dir, step_history, epoch_history, log_interval)
        
        is_best, should_stop = early_stopping.step(tracked_metric)
        save_checkpoint(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_score": early_stopping.best_score,
                "metrics": val_metrics
            },
            filepath=os.path.join(ckpt_dir, "checkpoint.pth.tar"),
            is_best=is_best
        )
        
        if should_stop:
            print(f"Early stopping triggered at epoch {epoch}. Best {es_cfg['metric']}: {early_stopping.best_score:.2f}")
            break

    if epoch_history:
        plot_loss_curves(
            [row["train_loss"] for row in epoch_history],
            save_path=os.path.join(ckpt_dir, "loss_curve.png")
        )

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True, help="Đường dẫn model config YAML")
    parser.add_argument("--dataset", type=str, default=None, help="Đường dẫn dataset config YAML (vd: configs/datasets/ktvic.yaml)")
    parser.add_argument("--log_interval", type=int, default=None, help="Ghi lại loss mỗi N steps (mặc định 200)")
    args = parser.parse_args()
    train_pipeline(args.config, log_interval=args.log_interval, dataset_config_path=args.dataset)

if __name__ == "__main__":
    main()
