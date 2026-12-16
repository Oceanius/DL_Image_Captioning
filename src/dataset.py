import sys
import json
from pathlib import Path
from collections import defaultdict
from typing import List, Tuple, Optional, Dict, Union, Sequence

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
import torchvision.transforms as transforms

try:
    from src.vocab import Vocabulary
except ImportError:
    from vocab import Vocabulary


def _get_image_filename(img_entry: dict) -> str:
    fname = img_entry.get("file_name") or img_entry.get("filename")
    if not fname:
        raise ValueError(f"Thiếu key 'file_name'/'filename' ở image id={img_entry.get('id')}")
    return fname


def _resolve_image_path(
    img_dir: Path,
    filename: str,
    extra_dirs: Optional[Sequence[Union[str, Path]]] = None,
) -> Path:
    candidates = [img_dir / filename]
    if extra_dirs:
        candidates.extend(Path(d) / filename for d in extra_dirs)
    for fallback_name in ("images", "train-images", "val-images", "test-images", "public-test-images"):
        candidates.append(img_dir.parent / fallback_name / filename)
        candidates.append(img_dir / fallback_name / filename)

    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Không tìm thấy ảnh '{filename}' tại: {img_dir / filename}")


def _resolve_feature_tensor(
    features_dict: Dict[str, torch.Tensor],
    image_id_str: str,
    json_stem: str
) -> torch.Tensor:
    if image_id_str in features_dict:
        return features_dict[image_id_str].float()
    prefixed_key = f"{json_stem}_{image_id_str}"
    if prefixed_key in features_dict:
        return features_dict[prefixed_key].float()
    raise KeyError(f"Không tìm thấy đặc trưng cho image_id='{image_id_str}' trong file .pt")


def get_transforms(image_size: int = 224) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])


class CocoCaptionDataset(Dataset):
    """Dataset đọc ảnh thô và câu chú thích từ file JSON chuẩn COCO đã tách từ ghép (UIT-ViIC / KTVIC).
    Mỗi mẫu train là cặp (image_id, caption). image_id luôn dùng str(image_id) làm khóa thống nhất.
    """

    def __init__(
        self,
        json_path: Union[str, Path],
        img_dir: Union[str, Path],
        vocab: Vocabulary,
        transform: Optional[transforms.Compose] = None,
        max_len: int = 25,
        image_dirs: Optional[Sequence[Union[str, Path]]] = None,
    ) -> None:
        self.json_path = Path(json_path)
        self.img_dir = Path(img_dir)
        self.image_dirs = list(image_dirs) if image_dirs else None
        self.vocab = vocab
        self.transform = transform if transform is not None else get_transforms(224)
        self.max_len = max_len

        if not self.json_path.exists():
            raise FileNotFoundError(f"Không tìm thấy JSON: {self.json_path}")

        with open(self.json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        if "images" not in data or "annotations" not in data:
            raise ValueError("Cấu trúc file JSON không hợp lệ!")

        id2filename: Dict[str, str] = {}
        for img in data["images"]:
            id2filename[str(img["id"])] = _get_image_filename(img)

        self.samples: List[Tuple[str, str, str]] = []
        for ann in data["annotations"]:
            image_id_str = str(ann["image_id"])
            if image_id_str not in id2filename:
                raise ValueError(f"Không tìm thấy image_id: {image_id_str}")

            caption = ann.get("caption", "")
            if not isinstance(caption, str) or not caption.strip():
                continue

            self.samples.append((image_id_str, id2filename[image_id_str], caption))

        if len(self.samples) == 0:
            raise ValueError("UITViICDataset không có mẫu hợp lệ!")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        _, filename, caption = self.samples[index]
        img_path = _resolve_image_path(self.img_dir, filename, self.image_dirs)

        with Image.open(img_path) as img:
            image = img.convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        numericalized = self.vocab.numericalize(
            caption,
            add_special_tokens=False,
            pretokenized=True
        )
        numericalized = numericalized[: max(0, self.max_len - 2)]
        caption_ids = (
            [self.vocab.stoi["<start>"]]
            + numericalized
            + [self.vocab.stoi["<end>"]]
        )
        caption_tensor = torch.tensor(caption_ids, dtype=torch.long)
        return image, caption_tensor


class PreExtractedFeatureDataset(Dataset):
    """Dataset nạp đặc trưng trích sẵn float16 với khóa str(image_id) cùng câu chú thích.
    Đặc trưng do extract_features.py tạo ra, shape [49, 2048], lưu dạng float16.
    Khi __getitem__ trả về sẽ cast lên float32 để tính toán trên GPU.
    """

    def __init__(
        self,
        features_path: Union[str, Path],
        json_path: Union[str, Path],
        vocab: Vocabulary,
        max_len: int = 25
    ) -> None:
        self.features_path = Path(features_path)
        self.json_path = Path(json_path)
        self.vocab = vocab
        self.max_len = max_len

        if not self.features_path.exists():
            raise FileNotFoundError(f"Không tìm thấy file đặc trưng: {self.features_path}")
        if not self.json_path.exists():
            raise FileNotFoundError(f"Không tìm thấy JSON: {self.json_path}")

        self.features_dict: Dict[str, torch.Tensor] = torch.load(
            self.features_path, map_location="cpu", mmap=True
        )
        self._json_stem = self.json_path.stem

        with open(self.json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        valid_ids = {str(img["id"]) for img in data.get("images", [])}
        self.samples: List[Tuple[str, str]] = []

        for ann in data.get("annotations", []):
            image_id_str = str(ann["image_id"])
            if valid_ids and image_id_str not in valid_ids:
                continue
            caption = ann.get("caption", "")
            if not isinstance(caption, str) or not caption.strip():
                continue
            self.samples.append((image_id_str, caption))

        if len(self.samples) == 0:
            raise ValueError("PreExtractedFeatureDataset không có mẫu hợp lệ!")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        image_id_str, caption = self.samples[index]
        feature = _resolve_feature_tensor(
            self.features_dict, image_id_str, self._json_stem
        )

        numericalized = self.vocab.numericalize(
            caption,
            add_special_tokens=False,
            pretokenized=True
        )
        numericalized = numericalized[: max(0, self.max_len - 2)]
        caption_ids = (
            [self.vocab.stoi["<start>"]]
            + numericalized
            + [self.vocab.stoi["<end>"]]
        )
        caption_tensor = torch.tensor(caption_ids, dtype=torch.long)
        return feature, caption_tensor


class CollateCaption:
    """Collate function cho tập Train: đệm caption bằng <pad_idx>, tính và trả kèm lengths.
    Không sắp xếp lại batch theo độ dài giảm dần.
    """

    def __init__(self, pad_idx: int = 0) -> None:
        self.pad_idx = pad_idx

    def __call__(
        self,
        batch: List[Tuple[torch.Tensor, torch.Tensor]]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_imgs = torch.stack([item[0] for item in batch], dim=0)
        captions = [item[1] for item in batch]

        batch_lengths = torch.tensor([len(cap) for cap in captions], dtype=torch.long)
        batch_captions = pad_sequence(
            captions,
            batch_first=True,
            padding_value=self.pad_idx
        )
        return batch_imgs, batch_captions, batch_lengths


class EvalDataset(Dataset):
    """Dataset chuyên biệt cho tập Validation/Test.
    Mỗi mẫu là một ảnh (hoặc feature) kèm mã định danh str(image_id) và TOÀN BỘ các câu tham chiếu chuẩn.
    """

    def __init__(
        self,
        json_path: Union[str, Path],
        vocab: Vocabulary,
        img_dir: Optional[Union[str, Path]] = None,
        features_path: Optional[Union[str, Path]] = None,
        transform: Optional[transforms.Compose] = None,
        image_dirs: Optional[Sequence[Union[str, Path]]] = None,
    ) -> None:
        self.json_path = Path(json_path)
        self.vocab = vocab
        self.img_dir = Path(img_dir) if img_dir is not None else None
        self.image_dirs = list(image_dirs) if image_dirs else None
        self.features_path = Path(features_path) if features_path is not None else None
        self.transform = transform if transform is not None else get_transforms(224)

        if self.features_path is None and self.img_dir is None:
            raise ValueError("Phải cung cấp ít nhất một trong hai: features_path hoặc img_dir!")

        self.features_dict: Optional[Dict[str, torch.Tensor]] = None
        if self.features_path is not None:
            if not self.features_path.exists():
                raise FileNotFoundError(f"Không tìm thấy file đặc trưng: {self.features_path}")
            self.features_dict = torch.load(self.features_path, map_location="cpu", mmap=True)

        if not self.json_path.exists():
            raise FileNotFoundError(f"Không tìm thấy JSON: {self.json_path}")

        self._json_stem = self.json_path.stem

        with open(self.json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.id2filename: Dict[str, str] = {}
        for img in data.get("images", []):
            self.id2filename[str(img["id"])] = _get_image_filename(img)

        grouped: Dict[str, List[str]] = defaultdict(list)
        for ann in data.get("annotations", []):
            image_id_str = str(ann["image_id"])
            if image_id_str not in self.id2filename:
                continue
            caption = ann.get("caption", "")
            if isinstance(caption, str) and caption.strip():
                grouped[image_id_str].append(caption)

        self.image_ids: List[str] = list(grouped.keys())
        self.id2refs: Dict[str, List[str]] = {
            img_id: [ref.replace(" _", "_").replace("_", " ") for ref in refs]
            for img_id, refs in grouped.items()
        }

        if len(self.image_ids) == 0:
            raise ValueError("EvalDataset không có mẫu hợp lệ!")

    def __len__(self) -> int:
        return len(self.image_ids)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, str, List[str]]:
        image_id_str = self.image_ids[index]
        references = self.id2refs[image_id_str]

        if self.features_dict is not None:
            data_tensor = _resolve_feature_tensor(
                self.features_dict, image_id_str, self._json_stem
            )
            return data_tensor, image_id_str, references

        assert self.img_dir is not None
        filename = self.id2filename[image_id_str]
        img_path = _resolve_image_path(self.img_dir, filename, self.image_dirs)
        with Image.open(img_path) as img:
            image = img.convert("RGB")
        if self.transform is not None:
            image = self.transform(image)

        return image, image_id_str, references


class CollateEval:
    """Collate function cho eval: gom ảnh/feature thành tensor batch, giữ nguyên image_ids và references."""

    def __call__(
        self,
        batch: List[Tuple[torch.Tensor, str, List[str]]]
    ) -> Tuple[torch.Tensor, List[str], List[List[str]]]:
        batch_data = torch.stack([item[0] for item in batch], dim=0)
        batch_image_ids = [item[1] for item in batch]
        batch_references = [item[2] for item in batch]
        return batch_data, batch_image_ids, batch_references


def get_dataloader(
    dataset: Dataset,
    pad_idx: int = 0,
    batch_size: int = 32,
    shuffle: bool = True,
    num_workers: int = 2
) -> DataLoader:
    """Tạo DataLoader huấn luyện sử dụng CollateCaption (trả về imgs, captions, lengths)."""
    return DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=CollateCaption(pad_idx=pad_idx)
    )


def get_eval_dataloader(
    json_path: Union[str, Path],
    vocab: Vocabulary,
    img_dir: Optional[Union[str, Path]] = None,
    features_path: Optional[Union[str, Path]] = None,
    transform: Optional[transforms.Compose] = None,
    batch_size: int = 32,
    image_dirs: Optional[Sequence[Union[str, Path]]] = None,
) -> DataLoader:
    """Tạo DataLoader đánh giá cho tập Val/Test sử dụng EvalDataset và CollateEval."""
    dataset = EvalDataset(
        json_path=json_path,
        vocab=vocab,
        img_dir=img_dir,
        features_path=features_path,
        transform=transform,
        image_dirs=image_dirs,
    )
    return DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=CollateEval()
    )


# Alias tương thích ngược nếu code cũ vẫn gọi các tên trước đây
UITViICDataset = CocoCaptionDataset
CaptionDataset = CocoCaptionDataset
KTVICDataset = CocoCaptionDataset
Flickr30kDataset = CocoCaptionDataset
Flickr30kViDataset = CocoCaptionDataset


if __name__ == "__main__":
    DATA_DIR = _PROJECT_ROOT / "data"
    vocab = Vocabulary.load(DATA_DIR / "vocab.json")
    print("Vocabulary size:", len(vocab))

    train_json = DATA_DIR / "train_clean.json"
    val_json = DATA_DIR / "val_clean.json"
    features_pt = DATA_DIR / "features_resnet50.pt"

    # 1. Test UITViICDataset + get_dataloader (ảnh thô)
    raw_train_ds = UITViICDataset(
        json_path=train_json,
        img_dir=DATA_DIR / "train-images",
        vocab=vocab,
        transform=get_transforms(224),
        max_len=25
    )
    raw_train_loader = get_dataloader(
        raw_train_ds, pad_idx=vocab.stoi["<pad>"], batch_size=4, shuffle=True, num_workers=0
    )
    imgs, caps, lens = next(iter(raw_train_loader))
    print(f"[UITViICDataset] imgs={imgs.shape}, caps={caps.shape}, lengths={lens.tolist()}")

    # 2. Test PreExtractedFeatureDataset + get_dataloader (features trích sẵn)
    if features_pt.exists():
        feat_train_ds = PreExtractedFeatureDataset(
            features_path=features_pt,
            json_path=train_json,
            vocab=vocab,
            max_len=25
        )
        feat_train_loader = get_dataloader(
            feat_train_ds, pad_idx=vocab.stoi["<pad>"], batch_size=4, shuffle=True, num_workers=0
        )
        feats, f_caps, f_lens = next(iter(feat_train_loader))
        print(f"[PreExtractedFeatureDataset] feats={feats.shape} ({feats.dtype}), caps={f_caps.shape}")

    # 3. Test get_eval_dataloader
    eval_loader = get_eval_dataloader(
        json_path=val_json,
        vocab=vocab,
        img_dir=DATA_DIR / "train-images",
        features_path=features_pt if features_pt.exists() else None,
        batch_size=4
    )
    b_data, b_ids, b_refs = next(iter(eval_loader))
    print(f"[EvalDataset] data={b_data.shape}, ids={b_ids[:2]}, refs_len={len(b_refs[0])}")
    print("\nDATASET HOẠT ĐỘNG TỐT!")