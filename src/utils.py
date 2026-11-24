import os
from typing import Dict, Any, Optional, List, Tuple
import torch
import matplotlib.pyplot as plt

def save_checkpoint(
    state: Dict[str, Any],
    filepath: str,
    is_best: bool = False
) -> None:
    raise NotImplementedError("Chưa cài đặt hàm save_checkpoint.")

def load_checkpoint(
    filepath: str,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    device: str = "cuda"
) -> Dict[str, Any]:
    raise NotImplementedError("Chưa cài đặt hàm load_checkpoint.")

def plot_loss_curves(
    train_losses: List[float],
    val_losses: List[float],
    save_path: Optional[str] = None
) -> None:
    raise NotImplementedError("Chưa cài đặt hàm plot_loss_curves.")

class EarlyStopping:

    def __init__(
        self,
        patience: int = 5,
        min_delta: float = 0.1,
        mode: str = "max"
    ) -> None:
        raise NotImplementedError("Chưa cài đặt hàm khởi tạo EarlyStopping.")

    def step(self, current_val_metric: float) -> Tuple[bool, bool]:
        raise NotImplementedError("Chưa cài đặt hàm step của EarlyStopping.")
