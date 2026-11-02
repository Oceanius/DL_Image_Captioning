import os
import json
import torch
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
from PIL import Image
import torchvision.transforms as transforms
import pickle
from vocab import Vocabulary  # Import class Vocabulary từ vocab.py

class KTVICDataset(Dataset):
    def __init__(self, json_path, img_dir, vocab, transform=None):
        """
        json_path: Đường dẫn file JSON nhãn (train_data.json hoặc test_data.json)
        img_dir: Thư mục chứa ảnh (data/images)
        vocab: Đã load từ file vocab.pkl
        transform: Các phép biến đổi ảnh (Resize, Normalize...)
        """
        self.img_dir = img_dir
        self.vocab = vocab
        self.transform = transform

        # Đọc dữ liệu từ file JSON KTVIC
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        # Đưa dữ liệu về dạng phẳng [(image_filename, caption_text)]
        self.samples = []
        
        # Tạo dictionary ánh xạ từ id -> filename (nếu JSON định dạng COCO)
        id2filename = {}
        if "images" in data:
            for img in data["images"]:
                id2filename[img["id"]] = img["filename"]
                
        if "annotations" in data:
            for ann in data["annotations"]:
                img_id = ann["image_id"]
                filename = id2filename.get(img_id, f"{str(img_id).zfill(12)}.jpg")
                self.samples.append((filename, ann["caption"]))
        elif "images" in data:
            for img in data["images"]:
                filename = img["filename"]
                caps = img.get("captions", [img.get("caption", "")])
                for cap in caps:
                    self.samples.append((filename, cap))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        filename, caption = self.samples[index]

        # 1. Đọc ảnh và ép kiểu RGB
        img_path = os.path.join(self.img_dir, filename)
        try:
            image = Image.open(img_path).convert("RGB")
        except Exception:
            # Nếu gặp ảnh lỗi hoặc thiếu, tạo ảnh xám giả định để tránh crash code
            image = Image.new("RGB", (224, 224), color=0)

        if self.transform is not None:
            image = self.transform(image)

        # 2. Mã hóa câu chú thích: <start> + [các từ đã mã hóa] + <end>
        numericalized = [self.vocab.stoi["<start>"]]
        numericalized.extend(self.vocab.numericalize(caption))
        numericalized.append(self.vocab.stoi["<end>"])

        return image, torch.tensor(numericalized)

class CollateCaption:
    """Hàm căn chỉnh độ dài (padding) các câu chú thích trong 1 batch"""
    def __init__(self, pad_idx):
        self.pad_idx = pad_idx

    def __call__(self, batch):
        imgs = [item[0] for item in batch]
        imgs = torch.stack(imgs, dim=0)

        targets = [item[1] for item in batch]
        # Pad thêm token <pad> cho các câu ngắn hơn
        targets = pad_sequence(targets, batch_first=True, padding_value=self.pad_idx)

        return imgs, targets

def get_loader(json_path, img_dir, vocab, transform, batch_size=32, shuffle=True, num_workers=2):
    dataset = KTVICDataset(json_path=json_path, img_dir=img_dir, vocab=vocab, transform=transform)
    pad_idx = vocab.stoi["<pad>"]

    loader = DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=CollateCaption(pad_idx=pad_idx)
    )
    return loader

# Khối kiểm thử module dataset.py
if __name__ == "__main__":
    # Load từ điển đã tạo từ bước trước
    with open("data/vocab.pkl", "rb") as f:
        vocab = pickle.load(f)

    # Định nghĩa biến đổi ảnh chuẩn ImageNet
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # Tạo DataLoader chạy thử
    loader = get_loader(
        json_path="data/train_data.json",
        img_dir="data/images",
        vocab=vocab,
        transform=transform,
        batch_size=4,
        shuffle=True,
        num_workers=0 # Để num_workers=0 trên Windows khi test
    )

    print("Đang kiểm thử nạp 1 batch dữ liệu...")
    for imgs, targets in loader:
        print("-> Kích thước Tensor Ảnh (Batch, Channels, Height, Width):", imgs.shape)
        print("-> Kích thước Tensor Caption (Batch, Max_Sequence_Length):", targets.shape)
        print("-> Một câu chú thích dạng số (Index):", targets[0])
        break