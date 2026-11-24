from typing import Tuple, Optional
import torch
import torch.nn as nn

class Captioner(nn.Module):
    def __init__(self, encoder: nn.Module, decoder: nn.Module, freeze_encoder: bool = True) -> None:
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.freeze_encoder = freeze_encoder
        if self.freeze_encoder and hasattr(self.encoder, "freeze_backbone"):
            self.encoder.freeze_backbone(True)

    def train(self, mode: bool = True) -> "Captioner":
        super().train(mode)
        if self.freeze_encoder:
            self.encoder.eval()
        return self
    

    # Hàm encode
    # Input: images_or_features (torch.Tensor): Tensor hình ảnh hoặc đặc trưng với shape (batch_size, 3, H, W) hoặc (batch_size, num_patches, feature_dim)
    # Output: features (torch.Tensor): Tensor đặc trưng với shape (batch_size, num_patches, feature_dim)
    def encode(self, images_or_features: torch.Tensor) -> torch.Tensor:
        if isinstance(self.encoder, nn.Identity):
            if images_or_features.dim() != 3:
                raise ValueError(
                    f"Expected 3D tensor [Batch, 49, 2048] for pre-extracted features, but got shape {images_or_features.shape}"
                )
            return self.encoder(images_or_features)
        else:
            if images_or_features.dim() != 4:
                raise ValueError(
                    f"Expected 4D tensor [Batch, 3, H, W] for raw images, but got shape {images_or_features.shape}"
                )
            return self.encoder(images_or_features)


    # Hàm forward
    # Input: images_or_features (torch.Tensor): Tensor hình ảnh hoặc đặc trưng với shape (batch_size, 3, H, W) hoặc (batch_size, num_patches, feature_dim)
    #        captions (torch.Tensor): Tensor câu chú thích với shape (batch_size, max_seq_len)
    #        lengths (Optional[torch.Tensor]): Tensor độ dài câu chú thích với shape (batch_size,)
    # Output: logits (torch.Tensor): Tensor xác suất dự đoán với shape (batch_size, max_seq_len - 1, vocab_size)
    #         alphas (Optional[torch.Tensor]): Tensor trọng số chú ý với shape (batch_size, max_seq_len - 1, num_patches) nếu decoder có attention, None nếu decoder không có attention
    def forward(self, images_or_features: torch.Tensor, captions: torch.Tensor, lengths: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        memory = self.encode(images_or_features)
        return self.decoder(memory, captions, lengths)