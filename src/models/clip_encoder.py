import torch
import torch.nn as nn
from transformers import CLIPVisionModel


class CLIPEncoder(nn.Module):
    """
    Encoder dùng CLIP ViT (mặc định openai/clip-vit-base-patch32).
    Output: [Batch, 49, 768] (bỏ token [CLS] đầu tiên).
    """

    def __init__(
        self,
        model_name: str = "openai/clip-vit-base-patch32",
        freeze: bool = True,
    ) -> None:
        super().__init__()
        self.backbone = CLIPVisionModel.from_pretrained(model_name)
        self.output_dim = self.backbone.config.hidden_size  # 768 với ViT-B/32, 1024 với ViT-L/14
        if freeze:
            self.freeze_backbone(True)

    def freeze_backbone(self, freeze: bool = True) -> None:
        for p in self.backbone.parameters():
            p.requires_grad = not freeze
        if freeze:
            self.backbone.eval()

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        outputs = self.backbone(pixel_values=images)
        #bỏ CLS
        return outputs.last_hidden_state[:, 1:, :]