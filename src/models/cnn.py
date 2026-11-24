import torch
import torch.nn as nn
from torchvision import models

class CNNEncoder(nn.Module):
    # Resnet 50 hoặc 101, bỏ FC và pooling, lấy biểu diễn đặc trưng
    def __init__(self, backbone: str = "resnet50", pretrained: bool = True) -> None:
        super().__init__()
        if backbone == "resnet50":
            weights = models.ResNet50_Weights.DEFAULT if pretrained else None
            resnet = models.resnet50(weights=weights)
        elif backbone == "resnet101":
            weights = models.ResNet101_Weights.DEFAULT if pretrained else None
            resnet = models.resnet101(weights=weights)
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")
        
        # Bỏ FC và pooling, lấy biểu diễn đặc trưng
        modules = list(resnet.children())[:-2]
        self.resnet = nn.Sequential(*modules)
        self.freeze_backbone(True)

    # Hàm đóng băng tham số
    def freeze_backbone(self, freeze: bool = True) -> None:
        for p in self.resnet.parameters():
            p.requires_grad = not freeze
        if freeze:
            self.resnet.eval()

    # Hàm forward
    # Input: images (torch.Tensor): Tensor hình ảnh với shape (batch_size, 3, H, W)
    # Output: features (torch.Tensor): Tensor đặc trưng với shape (batch_size, num_patches, feature_dim)
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        features = self.resnet(images)
        features = features.permute(0, 2, 3, 1).flatten(1, 2)
        return features