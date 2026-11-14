import json
from pathlib import Path
from collections import defaultdict

import torch
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence

from PIL import Image
import torchvision.transforms as transforms

try:
    from src.vocab import Vocabulary
except ImportError:
    from vocab import Vocabulary


# =====================================================
# 1. DATASET (Hỗ trợ cả UIT-ViIC và KTVIC)
# =====================================================

class CaptionDataset(Dataset):

    def __init__(self, json_path, img_dir, vocab, transform=None, mode="train"):
        """
        mode="train": trả về (image, caption_tensor) cho từng cặp ảnh-caption.
        mode="eval" : gom nhóm theo ảnh, trả về (image, list_references, image_id) để tính BLEU/CIDEr.
        """
        if mode not in ("train", "eval"):
            raise ValueError("mode phải là 'train' hoặc 'eval'!")

        self.json_path = Path(json_path)
        self.img_dir = Path(img_dir)
        self.vocab = vocab
        self.transform = transform
        self.mode = mode

        if not self.json_path.exists():
            raise FileNotFoundError(f"Không tìm thấy JSON: {self.json_path}")

        if not self.img_dir.exists():
            raise FileNotFoundError(f"Không tìm thấy thư mục ảnh: {self.img_dir}")

        with open(self.json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        if "images" not in data or "annotations" not in data:
            raise ValueError("Cấu trúc JSON không hợp lệ!")

        # Hỗ trợ cả key 'file_name' (UIT-ViIC) và 'filename' (KTVIC)
        id2filename = {}
        for img in data["images"]:
            fname = img.get("file_name") or img.get("filename")
            if not fname:
                raise ValueError(f"Thiếu tên file ảnh ở image id={img.get('id')}")
            id2filename[img["id"]] = fname

        self.samples = []

        if self.mode == "train":
            for ann in data["annotations"]:
                image_id = ann["image_id"]
                if image_id not in id2filename:
                    raise ValueError(f"Không tìm thấy image_id: {image_id}")

                caption = ann.get("caption", "")
                if not isinstance(caption, str) or not caption.strip():
                    continue

                self.samples.append((image_id, id2filename[image_id], caption))
        else:
            grouped = defaultdict(list)
            for ann in data["annotations"]:
                image_id = ann["image_id"]
                if image_id not in id2filename:
                    continue

                caption = ann.get("caption", "")
                if isinstance(caption, str) and caption.strip():
                    grouped[image_id].append(caption)

            for image_id, captions in grouped.items():
                self.samples.append((image_id, id2filename[image_id], captions))

        if len(self.samples) == 0:
            raise ValueError("Dataset không có mẫu hợp lệ!")

        print(f"Dataset [{self.mode}]: {self.json_path.name}")
        print(f"Số ảnh trong JSON: {len(data['images'])}")
        print(f"Số mẫu sử dụng: {len(self.samples)}")

    def __len__(self):
        return len(self.samples)

    def _load_image(self, filename):
        img_path = self.img_dir / filename

        if not img_path.exists():
            raise FileNotFoundError(f"Không tìm thấy ảnh: {img_path}")

        try:
            with Image.open(img_path) as img:
                image = img.convert("RGB")
        except Exception as e:
            raise RuntimeError(f"Lỗi đọc ảnh {img_path}: {e}") from e

        if self.transform is not None:
            image = self.transform(image)

        return image

    def __getitem__(self, index):
        if self.mode == "train":
            _, filename, caption = self.samples[index]
            image = self._load_image(filename)

            caption_ids = self.vocab.numericalize(
                caption,
                add_special_tokens=True,
                pretokenized=True
            )
            caption_tensor = torch.tensor(caption_ids, dtype=torch.long)
            return image, caption_tensor

        image_id, filename, captions = self.samples[index]
        image = self._load_image(filename)
        references = [cap.replace(" _", "_").replace("_", " ") for cap in captions]
        return image, references, image_id


# Giữ alias KTVICDataset để không hỏng code cũ nếu nơi khác đang import tên này
KTVICDataset = CaptionDataset


# =====================================================
# 2. COLLATE FUNCTIONS
# =====================================================

class CollateCaption:

    def __init__(self, pad_idx):
        self.pad_idx = pad_idx

    def __call__(self, batch):
        # Sắp xếp giảm dần theo độ dài caption để tương thích trực tiếp với LSTM
        batch.sort(key=lambda x: len(x[1]), reverse=True)

        images = [item[0] for item in batch]
        captions = [item[1] for item in batch]

        images = torch.stack(images, dim=0)
        lengths = torch.tensor([len(cap) for cap in captions], dtype=torch.long)

        captions = pad_sequence(
            captions,
            batch_first=True,
            padding_value=self.pad_idx
        )

        return images, captions, lengths


class CollateEval:

    def __call__(self, batch):
        images = torch.stack([item[0] for item in batch], dim=0)
        references = [item[1] for item in batch]
        image_ids = [item[2] for item in batch]
        return images, references, image_ids


# =====================================================
# 3. IMAGE TRANSFORM
# =====================================================

def get_transforms(image_size=224):
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])


# =====================================================
# 4. CREATE DATALOADER
# =====================================================

def get_loader(
    json_path,
    img_dir,
    vocab,
    transform=None,
    batch_size=32,
    shuffle=True,
    num_workers=0,
    mode="train"
):
    dataset = CaptionDataset(
        json_path=json_path,
        img_dir=img_dir,
        vocab=vocab,
        transform=transform,
        mode=mode
    )

    if mode == "train":
        pad_idx = vocab.stoi["<pad>"]
        collate_fn = CollateCaption(pad_idx)
    else:
        collate_fn = CollateEval()
        shuffle = False

    loader = DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_fn
    )

    return loader


# =====================================================
# 5. TEST DATASET
# =====================================================

if __name__ == "__main__":
    CURRENT_DIR = Path(__file__).resolve().parent
    PROJECT_ROOT = CURRENT_DIR.parent if CURRENT_DIR.name == "src" else CURRENT_DIR
    DATA_DIR = PROJECT_ROOT / "data"

    vocab_path = DATA_DIR / "vocab.pkl"
    vocab = Vocabulary.load(vocab_path)
    print("Vocabulary size:", len(vocab))

    transform = get_transforms(image_size=224)

    json_path = DATA_DIR / "train_clean.json"
    if not json_path.exists():
        json_path = DATA_DIR / "train_data.json"

    train_loader = get_loader(
        json_path=json_path,
        img_dir=DATA_DIR / "train-images",
        vocab=vocab,
        transform=transform,
        batch_size=4,
        shuffle=True,
        num_workers=0,
        mode="train"
    )

    print("\nĐang kiểm thử DataLoader...")

    for images, captions, lengths in train_loader:
        print("\n========== KẾT QUẢ ==========")
        print("Image tensor:", images.shape)
        print("Caption tensor:", captions.shape)
        print("Lengths tensor:", lengths.tolist())
        print("Image dtype:", images.dtype)
        print("Caption dtype:", captions.dtype)
        print("Caption ID[0]:", captions[0].tolist())
        print("Caption decode[0]:", vocab.decode(captions[0].tolist()))
        print("\nDATASET HOẠT ĐỘNG TỐT!")
        break