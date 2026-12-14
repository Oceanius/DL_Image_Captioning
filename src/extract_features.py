import argparse
import json
from pathlib import Path
import sys
from typing import Dict, List, Optional, Sequence, Union

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from PIL import Image
from tqdm import tqdm
import yaml


CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent if CURRENT_DIR.name == "src" else CURRENT_DIR
DATA_DIR = PROJECT_ROOT / "data"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.cnn import CNNEncoder



def _get_default_transform(image_size: int = 224) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

def _get_clip_transform(image_size: int = 224) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize(image_size, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.48145466, 0.4578275, 0.40821073],
            std=[0.26862954, 0.26130258, 0.27577711],
        ),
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
    device: str = "cuda",
    image_dirs: Optional[Sequence[Union[str, Path]]] = None,
) -> Dict[str, torch.Tensor]:
    """
    Duyệt danh sách ảnh từ các file JSON sạch, chạy CNN/CLIP backbone và lưu vào 1 file .pt duy nhất:
    {str(image_id): tensor_float16 [49, D]}.
    """
    if isinstance(json_paths, (str, Path)):
        json_paths = [str(json_paths)]

    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    print(f"Thiết bị trích xuất đặc trưng: {dev}")

    # Danh sách thư mục tìm ảnh (ưu tiên image_dirs/image_dir truyền vào, sau đó tự tìm trong các thư mục chuẩn)
    primary_dir = Path(image_dir)
    search_dirs: List[Path] = []
    candidates = [primary_dir]
    if image_dirs:
        candidates.extend(Path(d) for d in image_dirs)
    candidates.extend([
        primary_dir.parent / "images",
        primary_dir.parent / "train-images",
        primary_dir.parent / "val-images",
        primary_dir.parent / "test-images",
        primary_dir.parent / "public-test-images",
        DATA_DIR / "images",
        DATA_DIR / "train-images",
        DATA_DIR / "public-test-images",
    ])
    for candidate in candidates:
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

    if "clip" in backbone_name.lower():
        from src.models.clip_encoder import CLIPEncoder
        encoder = CLIPEncoder(model_name=backbone_name, freeze=True).to(dev)
        transform = _get_clip_transform(image_size=224)
    else:
        encoder = CNNEncoder(backbone=backbone_name, pretrained=True).to(dev)
        transform = _get_default_transform(image_size=224)
    encoder.eval()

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


def _resolve_project_path(value: Union[str, Path]) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract feature caches for the splits in a dataset YAML."
    )
    parser.add_argument("--dataset-config", required=True, help="Dataset YAML path.")
    parser.add_argument(
        "--backbone",
        choices=("resnet50", "clip"),
        default="resnet50",
        help="Encoder to extract: resnet50 or clip.",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
    )
    parser.add_argument(
        "--output-file",
        default=None,
        help="Output .pt path (default: use features_dir from the dataset YAML).",
    )
    args = parser.parse_args()

    config_path = _resolve_project_path(args.dataset_config)
    if not config_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy dataset config: {config_path}")
    with config_path.open("r", encoding="utf-8") as file:
        raw_config = yaml.safe_load(file) or {}
    dataset_config = raw_config.get("dataset", raw_config)

    required_keys = ("train_json", "val_json", "test_json", "image_dir")
    missing = [key for key in required_keys if not dataset_config.get(key)]
    if missing:
        raise ValueError(
            f"Dataset config thiếu các khóa bắt buộc: {', '.join(missing)}"
        )
    json_splits = [
        _resolve_project_path(dataset_config[key])
        for key in ("train_json", "val_json", "test_json")
    ]
    for json_path in json_splits:
        if not json_path.is_file():
            raise FileNotFoundError(f"Không tìm thấy JSON split: {json_path}")

    image_dir = _resolve_project_path(dataset_config["image_dir"])
    if not image_dir.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục ảnh: {image_dir}")
    image_dirs = [
        _resolve_project_path(path)
        for path in dataset_config.get("image_dirs", [])
    ]

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Đã chọn CUDA nhưng PyTorch không phát hiện GPU CUDA.")
    device = (
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto"
        else args.device
    )

    if args.backbone == "clip":
        backbone_name = "openai/clip-vit-base-patch32"
        feature_filename = "features_clip_vit_b32.pt"
    else:
        backbone_name = "resnet50"
        feature_filename = "features_resnet50.pt"

    if args.output_file:
        output_file = _resolve_project_path(args.output_file)
    else:
        features_dir = dataset_config.get("features_dir")
        if not features_dir:
            raise ValueError(
                "Dataset config cần khai báo features_dir hoặc dùng --output-file."
            )
        output_file = _resolve_project_path(features_dir) / feature_filename

    extract_and_save_dataset_features(
        json_paths=[str(path) for path in json_splits],
        image_dir=str(image_dir),
        image_dirs=image_dirs,
        output_file=str(output_file),
        backbone_name=backbone_name,
        batch_size=args.batch_size,
        device=device,
    )


if __name__ == "__main__":
    main()
