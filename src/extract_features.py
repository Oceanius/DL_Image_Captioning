import os
import json
from typing import Optional, Dict, List, Union
import torch
import torch.nn as nn
from torchvision import transforms
from tqdm import tqdm
from PIL import Image
from .cnn_encoder import CNNEncoder


# Trích xuất đặc trưng từ một hình ảnh duy nhất
# Input:     img_path (str): Đường dẫn đến hình ảnh.
#            encoder (CNNEncoder): Mô hình CNN đã được huấn luyện.
#            transform (transforms.Compose): Chuỗi các phép biến đổi hình ảnh. 
#            device (str): Thiết bị để thực hiện tính toán ("cuda" hoặc "cpu").
# Output:    feature (torch.Tensor): Tensor đặc trưng với shape (num_patches, feature_dim).
def extract_single_image_feature(
    img_path: str,
    encoder: CNNEncoder,
    transform: transforms.Compose,
    device: str = "cuda"
) -> torch.Tensor:
    image = Image.open(img_path).convert("RGB")
    tensor_img = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        feature = encoder(tensor_img)
    return feature.squeeze(0).half().cpu()


# Trích xuất đặc trưng từ toàn bộ tập dữ liệu và lưu vào file .pt
# Input:     json_paths (Union[str, List[str]]): Đường dẫn đến file JSON chứa thông tin hình ảnh.
#            image_dir (str): Thư mục chứa hình ảnh.
#            output_file (str): Đường dẫn đến file .pt để lưu đặc trưng.
#            backbone_name (str): Tên mô hình CNN ("resnet50" hoặc "resnet101").
#            batch_size (int): Kích thước batch để trích xuất đặc trưng
#            device (str): Thiết bị để thực hiện tính toán ("cuda" hoặc "cpu").
# Output:    None (lưu đặc trưng vào file .pt)
def extract_and_save_dataset_features(
    json_paths: Union[str, List[str]],
    image_dir: str,
    output_file: str,
    backbone_name: str = "resnet50",
    batch_size: int = 64,
    device: str = "cuda"
) -> None:
    if isinstance(json_paths, str):
        json_paths = [json_paths]
        
    device = torch.device(device if torch.cuda.is_available() else "cpu")
    encoder = CNNEncoder(backbone=backbone_name, pretrained=True).to(device)
    encoder.freeze_backbone(True)
    encoder.eval()

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    unique_images: Dict[str, str] = {}
    for j_path in json_paths:
        with open(j_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        for img in data.get("images", []):
            img_id_str = str(img["id"])
            if img_id_str not in unique_images:
                unique_images[img_id_str] = img["file_name"]

    img_ids = list(unique_images.keys())
    features_dict: Dict[str, torch.Tensor] = {}

    for i in tqdm(range(0, len(img_ids), batch_size), desc="Extracting features"):
        batch_ids = img_ids[i:i + batch_size]
        batch_tensors = []
        valid_ids = []

        for img_id in batch_ids:
            file_name = unique_images[img_id]
            file_path = os.path.join(image_dir, file_name)
            if not os.path.exists(file_path):
                continue
            image = Image.open(file_path).convert("RGB")
            batch_tensors.append(transform(image))
            valid_ids.append(img_id)

        if not batch_tensors:
            continue

        batch_input = torch.stack(batch_tensors).to(device)
        with torch.no_grad():
            batch_feats = encoder(batch_input)
            batch_feats = batch_feats.half().cpu()

        for idx, img_id in enumerate(valid_ids):
            features_dict[img_id] = batch_feats[idx]

    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    torch.save(features_dict, output_file)



def main() -> None:
    json_splits = [
        "data/train_clean.json",
        "data/val_clean.json",
        "data/test_clean.json"
    ]
    image_dir = "data/images"
    output_file = "data/features_resnet50.pt"
    extract_and_save_dataset_features(json_splits, image_dir, output_file)

if __name__ == "__main__":
    main()
