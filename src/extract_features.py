import json
from pathlib import Path
from typing import Dict, List, Union

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from PIL import Image
from tqdm import tqdm


CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent if CURRENT_DIR.name == "src" else CURRENT_DIR
DATA_DIR = PROJECT_ROOT / "data"


class SpatialResNetExtractor(nn.Module):
    """
    Backbone trích xuất feature map không gian [Batch, 49, 2048] từ ảnh [Batch, 3, 224, 224].
    Hoàn toàn trùng khớp với kiến trúc CNNEncoder chuẩn của dự án.
    """

    def __init__(self, backbone: str = "resnet50", pretrained: bool = True) -> None:
        super().__init__()
        if backbone == "resnet50":
            weights = models.ResNet50_Weights.DEFAULT if pretrained else None
            net = models.resnet50(weights=weights)
        elif backbone == "resnet101":
            weights = models.ResNet101_Weights.DEFAULT if pretrained else None
            net = models.resnet101(weights=weights)
        else:
            raise ValueError(f"Backbone không hỗ trợ: {backbone}")

        # Bỏ AdaptiveAvgPool2d và Linear fc -> giữ lại tới conv5 [B, 2048, 7, 7]
        self.features = nn.Sequential(*list(net.children())[:-2])
        for param in self.features.parameters():
            param.requires_grad = False

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        feat = self.features(images)          # [B, 2048, 7, 7]
        b, c, h, w = feat.shape
        feat = feat.permute(0, 2, 3, 1)       # [B, 7, 7, 2048]
        return feat.reshape(b, h * w, c)      # [B, 49, 2048]


def _get_default_transform(image_size: int = 224) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])


def _resolve_image_path(filename: str, search_dirs: List[Path]) -> Path:
    for d in search_dirs:
        candidate = d / filename
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"Không tìm thấy ảnh '{filename}' trong các thư mục: {[str(d) for d in search_dirs]}"
    )


class _ImageListDataset(Dataset):
    def __init__(
        self,
        items: List[tuple[str, Path]],
        transform: transforms.Compose
    ) -> None:
        self.items = items
        self.transform = transform

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        image_id_str, img_path = self.items[idx]
        with Image.open(img_path) as img:
            image = img.convert("RGB")
        return image_id_str, self.transform(image)


def extract_single_image_feature(
    img_path: str,
    encoder: nn.Module,
    transform: transforms.Compose,
    device: str = "cuda"
) -> torch.Tensor:
    """
    Trích xuất feature map đặc trưng không gian của một ảnh đơn lẻ.
    Output: Tensor float16 kích thước [49, 2048].
    """
    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    encoder = encoder.to(dev).eval()

    with Image.open(img_path) as img:
        image = img.convert("RGB")

    img_tensor = transform(image).unsqueeze(0).to(dev)  # [1, 3, 224, 224]

    with torch.no_grad():
        feat = encoder(img_tensor)  # [1, 49, 2048]

    return feat.squeeze(0).half().cpu()


def extract_and_save_dataset_features(
    json_paths: Union[str, List[str]],
    image_dir: str,
    output_file: str,
    backbone_name: str = "resnet50",
    batch_size: int = 64,
    device: str = "cuda"
) -> Dict[str, torch.Tensor]:
    """
    Duyệt danh sách ảnh từ các file JSON sạch, chạy CNN backbone và lưu vào 1 file .pt duy nhất:
    {str(image_id): tensor_float16 [49, 2048]}.
    """
    if isinstance(json_paths, (str, Path)):
        json_paths = [str(json_paths)]

    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    print(f"Thiết bị trích xuất đặc trưng: {dev}")

    # Danh sách thư mục tìm ảnh (ưu tiên image_dir truyền vào, sau đó tự tìm trong train-images / public-test-images)
    primary_dir = Path(image_dir)
    search_dirs = []
    for candidate in [
        primary_dir,
        DATA_DIR / "images",
        DATA_DIR / "train-images",
        DATA_DIR / "public-test-images"
    ]:
        if candidate.exists() and candidate not in search_dirs:
            search_dirs.append(candidate)

    # Gom danh sách ảnh duy nhất từ các file JSON
    unique_items: Dict[str, Path] = {}
    duplicate_id_count = 0

    for j_path in json_paths:
        path = Path(j_path)
        if not path.exists():
            print(f"[Cảnh báo] Không tìm thấy file JSON: {path}, bỏ qua.")
            continue

        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)

        for img in data.get("images", []):
            img_id_str = str(img["id"])
            fname = img.get("file_name") or img.get("filename")
            resolved_path = _resolve_image_path(fname, search_dirs)

            if img_id_str in unique_items:
                if unique_items[img_id_str] != resolved_path:
                    duplicate_id_count += 1
                    # Nếu ID giữa tập test và train trùng số, thêm tiền tố tên file JSON để không ghi đè
                    img_id_str = f"{path.stem}_{img_id_str}"
                else:
                    continue

            unique_items[img_id_str] = resolved_path

    if duplicate_id_count > 0:
        print(f"[Lưu ý] Phát hiện {duplicate_id_count} image_id trùng giữa các tập, đã tự gắn tiền tố phân biệt.")

    print(f"Tổng số ảnh cần trích xuất đặc trưng: {len(unique_items)}")

    encoder = SpatialResNetExtractor(backbone=backbone_name, pretrained=True).to(dev)
    encoder.eval()

    transform = _get_default_transform(image_size=224)
    dataset = _ImageListDataset(list(unique_items.items()), transform=transform)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    features_dict: Dict[str, torch.Tensor] = {}

    with torch.no_grad():
        for batch_ids, batch_imgs in tqdm(loader, desc="Extracting features"):
            batch_imgs = batch_imgs.to(dev)
            batch_feats = encoder(batch_imgs)        # [B, 49, 2048]
            batch_feats = batch_feats.half().cpu()   # float16 trên CPU

            for img_id_str, feat in zip(batch_ids, batch_feats):
                features_dict[img_id_str] = feat.clone()

    out_path = Path(output_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(features_dict, out_path)

    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"Đã lưu thành công {len(features_dict)} feature maps tại: {out_path} ({size_mb:.1f} MB)")
    return features_dict


def main() -> None:
    json_splits = [
        str(DATA_DIR / "train_clean.json"),
        str(DATA_DIR / "val_clean.json"),
        str(DATA_DIR / "test_clean.json")
    ]
    extract_and_save_dataset_features(
        json_paths=json_splits,
        image_dir=str(DATA_DIR / "images"),
        output_file=str(DATA_DIR / "features_resnet50.pt"),
        backbone_name="resnet50",
        batch_size=32,
        device="cuda"
    )


if __name__ == "__main__":
    main()
