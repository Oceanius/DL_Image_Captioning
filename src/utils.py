import os
import shutil
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple

import yaml
import torch
import matplotlib.pyplot as plt

def save_checkpoint(
    state: Dict[str, Any],
    filepath: str,
    is_best: bool = False
) -> None:
    """
    Lưu checkpoint huấn luyện (gồm model state_dict, optimizer, epoch, score).
    Nếu is_best=True, tự động lưu đè một bản sao thành 'best_model.pth.tar' trong cùng thư mục.

    Args:
        state (Dict[str, Any]): Dictionary chứa trạng thái cần lưu.
        filepath (str): Đường dẫn lưu file checkpoint định kỳ (vd: checkpoints/cnn_lstm/checkpoint.pth.tar).
        is_best (bool): Cờ đánh dấu checkpoint này đạt kỷ lục mới.
    """
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)

    # Lưu file checkpoint thông thường
    torch.save(state, path)

    # Nếu là best checkpoint, nhân bản sang best_model.pth.tar
    if is_best:
        best_path = path.parent / "best_model.pth.tar"
        shutil.copyfile(path, best_path)
        print(f"  [+] Đã lưu kỷ lục mới (Best Checkpoint) tại: {best_path}")


def load_checkpoint(
    filepath: str,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    device: str = "cuda"
) -> Dict[str, Any]:
    """
    Nạp lại trạng thái mô hình (và optimizer nếu có) từ checkpoint đã lưu trên đĩa.

    Args:
        filepath (str): Đường dẫn tới file checkpoint (.pth.tar).
        model (torch.nn.Module): Đối tượng Captioner cần nạp trọng số.
        optimizer (torch.optim.Optimizer, optional): Optimizer cần nạp trạng thái bước học.
        device (str): Thiết bị nạp ('cuda' hoặc 'cpu').

    Returns:
        Dict[str, Any]: Dictionary dữ liệu gốc của checkpoint.
    """
    path = Path(filepath)
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy file checkpoint tại: {filepath}")

    target_device = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    checkpoint = torch.load(path, map_location=target_device)

    # 1. Nạp trọng số Model
    if "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    elif "state_dict" in checkpoint:
        model.load_state_dict(checkpoint["state_dict"])
    else:
        # Trường hợp file lưu trực tiếp model state_dict
        model.load_state_dict(checkpoint)

    # 2. Nạp trạng thái Optimizer (nếu truyền vào)
    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    epoch_info = checkpoint.get("epoch", "N/A")
    score_info = checkpoint.get("best_score", checkpoint.get("metrics", "N/A"))
    print(f"Đã nạp thành công checkpoint từ: {filepath} (Epoch: {epoch_info}, Score: {score_info})")

    return checkpoint

class EarlyStopping:
    """
    Theo dõi metric đánh giá (mặc định CIDEr với mode='max') và quyết định cờ dừng sớm.
    Vì metric trong dự án dùng thang 100, min_delta mặc định là 0.1 để phản ánh biến động thực tế.
    """

    def __init__(
        self,
        patience: int = 5,
        min_delta: float = 0.1,
        mode: str = "max"
    ) -> None:
        """
        Args:
            patience (int): Số epoch liên tiếp không cải thiện cho phép trước khi dừng.
            min_delta (float): Mức cải thiện tối thiểu để được công nhận kỷ lục mới.
            mode (str): 'max' (theo dõi CIDEr/BLEU) hoặc 'min' (theo dõi Val Loss).
        """
        if mode not in ("max", "min"):
            raise ValueError("mode của EarlyStopping phải là 'max' hoặc 'min'!")

        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode

        self.best_score: float = -float("inf") if mode == "max" else float("inf")
        self.counter: int = 0
        self.early_stop: bool = False

    def step(self, current_val_metric: float) -> Tuple[bool, bool]:
        """
        Cập nhật metric epoch hiện tại.

        Returns:
            Tuple[bool, bool]: (is_best, should_stop)
                - is_best: True nếu đạt kỷ lục mới.
                - should_stop: True nếu đã vượt quá số epoch kiên nhẫn (patience).
        """
        is_best = False

        if self.mode == "max":
            # Cải thiện lớn hơn min_delta
            if current_val_metric > self.best_score + self.min_delta:
                self.best_score = current_val_metric
                self.counter = 0
                is_best = True
            else:
                self.counter += 1
        else:
            # Giảm sâu hơn min_delta
            if current_val_metric < self.best_score - self.min_delta:
                self.best_score = current_val_metric
                self.counter = 0
                is_best = True
            else:
                self.counter += 1

        if self.counter >= self.patience:
            self.early_stop = True

        return is_best, self.early_stop

def plot_loss_curves(
    train_losses: List[float],
    val_losses: Optional[List[float]] = None,
    save_path: Optional[str] = None
) -> None:
    """
    Vẽ biểu đồ đường cong mất mát qua các epoch và lưu ra file ảnh nếu có yêu cầu.

    Args:
        train_losses (List[float]): Danh sách Train Loss qua các epoch.
        val_losses (List[float], optional): Danh sách Val Loss qua các epoch (nếu có).
        save_path (str, optional): Đường dẫn lưu file ảnh (vd: 'checkpoints/loss.png').
    """
    epochs = range(1, len(train_losses) + 1)

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, train_losses, "b-o", label="Train Loss", linewidth=2)

    if val_losses is not None and len(val_losses) > 0:
        plt.plot(epochs, val_losses, "r--s", label="Validation Loss", linewidth=2)

    plt.title("Training Loss Curve")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()
    plt.tight_layout()

    if save_path:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out_path, dpi=300)
        print(f"Đã lưu biểu đồ Loss tại: {out_path}")

    plt.show()
    plt.close()


def _namespace_output_dir(raw_dir: str, dataset_name: str) -> str:
    """Chèn tên dataset vào đường dẫn output/checkpoint (vd: checkpoints/cnn_lstm -> checkpoints/ktvic/cnn_lstm)."""
    parts = list(Path(raw_dir).parts)
    if dataset_name in parts:
        return Path(*parts).as_posix()
    if parts and parts[0] == "checkpoints":
        return Path(parts[0], dataset_name, *parts[1:]).as_posix()
    return (Path(raw_dir) / dataset_name).as_posix()


def load_merged_config(
    config_path: str,
    dataset_config_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Đọc model config YAML và (tùy chọn) merge với dataset config YAML."""
    with open(config_path, "r", encoding="utf-8") as f:
        cfg: Dict[str, Any] = yaml.safe_load(f) or {}

    if not dataset_config_path:
        return cfg

    with open(dataset_config_path, "r", encoding="utf-8") as f:
        ds_raw: Dict[str, Any] = yaml.safe_load(f) or {}

    ds_cfg = ds_raw.get("dataset", ds_raw)
    cfg.setdefault("dataset", {}).update(ds_cfg)

    features_dir = ds_cfg.get("features_dir")
    if features_dir and "features_file" not in ds_cfg:
        base_feat = cfg.get("cache", {}).get("features_file") or cfg["dataset"].get("features_file")
        if base_feat:
            resolved_feat = (Path(features_dir) / Path(base_feat).name).as_posix()
            cfg["dataset"]["features_file"] = resolved_feat
            cfg.setdefault("cache", {})["features_file"] = resolved_feat
            cfg["cache"]["dir"] = str(Path(features_dir).as_posix())

    ds_name = cfg["dataset"].get("name")
    if ds_name:
        if "project" in cfg and cfg["project"].get("output_dir"):
            cfg["project"]["output_dir"] = _namespace_output_dir(cfg["project"]["output_dir"], ds_name)
        if "training" in cfg and cfg["training"].get("checkpoint_dir"):
            cfg["training"]["checkpoint_dir"] = _namespace_output_dir(cfg["training"]["checkpoint_dir"], ds_name)

    return cfg