import os
import argparse
import sys
from pathlib import Path
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.models.captioner import Captioner
from src.models.lstm_attention import LSTM_Attention
from src.models.cnn import CNNEncoder
from src.vocab import Vocabulary
from src.dataset import PreExtractedFeatureDataset, UITViICDataset, get_dataloader, get_eval_dataloader
from src.utils import EarlyStopping, save_checkpoint
from src.inference import evaluate_model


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
    pad_idx: int = 0
) -> float:
    model.train()
    running_loss = 0.0
    pbar = tqdm(loader, desc=f"Epoch {epoch_idx:02d}/{total_epochs} [Train]")
    
    for features_or_imgs, captions, lengths in pbar:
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
        
        running_loss += loss.item()
        pbar.set_postfix({"Loss": f"{loss.item():.4f}"})
        
    return running_loss / len(loader)


# Hàm huấn luyện toàn bộ pipeline
def train_pipeline(config_path: str) -> None:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
        
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    vocab = Vocabulary.from_json(cfg["dataset"]["vocab_path"])
    vocab_size = len(vocab)
    pad_idx = vocab.stoi["<pad>"]
    
    features_file = cfg["dataset"].get("features_file")
    use_pre_extracted = features_file is not None and os.path.exists(features_file)
    
    if use_pre_extracted:
        train_ds = PreExtractedFeatureDataset(
            features_path=features_file,
            json_path=cfg["dataset"]["train_json"],
            vocab=vocab,
            max_len=cfg["dataset"]["max_len"]
        )
        encoder = nn.Identity()
    else:
        train_ds = UITViICDataset(
            json_path=cfg["dataset"]["train_json"],
            img_dir=cfg["dataset"]["image_dir"],
            vocab=vocab,
            max_len=cfg["dataset"]["max_len"]
        )
        encoder = CNNEncoder(
            backbone=cfg["model"]["encoder"]["backbone"],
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
        batch_size=cfg["training"]["batch_size"]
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
            dropout=cfg["model"]["decoder"].get("dropout", 0.2)
        )
    else:
        decoder = LSTM_Attention(
            vocab_size=vocab_size,
            embed_dim=cfg["model"]["decoder"]["embed_dim"],
            encoder_dim=cfg["model"]["decoder"]["encoder_dim"],
            decoder_dim=cfg["model"]["decoder"]["hidden_dim"],
            attention_dim=cfg["model"]["decoder"]["attention_dim"],
            dropout=cfg["model"]["decoder"]["dropout"]
        )
    
    model = Captioner(
        encoder=encoder,
        decoder=decoder,
        freeze_encoder=cfg["model"]["encoder"]["freeze"]
    ).to(device)
    
    criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)
    optimizer = optim.Adam(model.parameters(), lr=float(cfg["training"]["learning_rate"]))
    
    es_cfg = cfg["training"]["early_stopping"]
    early_stopping = EarlyStopping(
        patience=es_cfg["patience"],
        min_delta=es_cfg["min_delta"],
        mode=es_cfg["mode"]
    )
    
    ckpt_dir = cfg["training"]["checkpoint_dir"]
    os.makedirs(ckpt_dir, exist_ok=True)
    
    num_epochs = cfg["training"]["num_epochs"]
    grad_clip = float(cfg["training"].get("grad_clip", 5.0))
    alpha_c = float(cfg["training"].get("alpha_c", 1.0))

    for epoch in range(1, num_epochs + 1):
        train_loss = train_one_epoch(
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
            pad_idx=pad_idx
        )
        
        val_metrics = evaluate_model(model, val_loader, vocab, method="greedy", device=device)
        tracked_metric = val_metrics.get(es_cfg["metric"], 0.0)
        
        print(
            f"Epoch {epoch:02d} | Train Loss: {train_loss:.4f} | "
            f"Val CIDEr: {val_metrics.get('CIDEr', 0.0):.2f} | "
            f"Val BLEU-4: {val_metrics.get('BLEU-4', 0.0):.2f}"
        )
        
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

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()
    train_pipeline(args.config)

if __name__ == "__main__":
    main()
