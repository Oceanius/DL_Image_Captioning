# DL Image Captioning

Dự án sinh chú thích ảnh bằng tiếng Việt. Hệ thống kết hợp các bộ mã hóa ảnh ResNet-50 hoặc CLIP với các bộ giải mã CNN-LSTM, LSTM có cơ chế Attention hoặc Transformer để tạo câu mô tả cho một hình ảnh.

## Tính năng

- Hỗ trợ hai bộ dữ liệu tiếng Việt: UIT-ViIC và KTVIC.
- Hỗ trợ hai encoder: ResNet-50 và CLIP ViT-B/32.
- Hỗ trợ ba kiểu decoder:
  - LSTM Baseline.
  - LSTM với Bahdanau Attention.
  - Transformer Decoder.
- Greedy Search và Beam Search.
- Đánh giá bằng BLEU-1/2/3/4, CIDEr và ROUGE-L.
- Lưu checkpoint, early stopping, learning-rate scheduler và lịch sử huấn luyện.

## Cấu trúc dự án

```text
DL_Image_Captioning/
├── configs/
│   ├── cnn_lstm_baseline_config.yaml
│   ├── cnn_lstm_attention_config.yaml
│   ├── cnn_transformer_config.yaml
│   ├── clip_lstm_attention_config.yaml
│   ├── clip_transformer_config.yaml
│   └── datasets/
│       ├── uit_viic.yaml
│       └── ktvic.yaml
├── notebooks/
│   ├── eda_and_preprocess.ipynb
│   ├── extract_features.ipynb
│   ├── train_lstm_baseline.ipynb
│   ├── train_lstm_attention.ipynb
│   ├── train_transformer.ipynb
│   └── evaluation_comparision.ipynb
├── src/
│   ├── clean_annotations.py
│   ├── vocab.py
│   ├── extract_features.py
│   ├── dataset.py
│   ├── train.py
│   ├── evaluate.py
│   ├── inference.py
│   ├── metrics.py
│   └── models/
├── requirements.txt
└── README.md
```

## Mô hình được hỗ trợ

| Encoder | Decoder | File cấu hình |
|---|---|---|
| ResNet-50 | LSTM Baseline | `configs/cnn_lstm_baseline_config.yaml` |
| ResNet-50 | LSTM Attention | `configs/cnn_lstm_attention_config.yaml` |
| ResNet-50 | Transformer | `configs/cnn_transformer_config.yaml` |
| CLIP ViT-B/32 | LSTM Attention | `configs/clip_lstm_attention_config.yaml` |
| CLIP ViT-B/32 | Transformer | `configs/clip_transformer_config.yaml` |

## Cài đặt

Yêu cầu:

- Python 3.9 trở lên.
- PyTorch và CUDA (khuyến nghị) để huấn luyện nhanh; chương trình có thể tự chuyển sang CPU.
- Kết nối Internet lần đầu để tải trọng số pretrained và dữ liệu.

Tạo môi trường và cài thư viện:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install gdown
```

Nếu PowerShell chặn kích hoạt môi trường, dùng:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## Chuẩn bị dữ liệu

Các file dữ liệu và checkpoint không được lưu trực tiếp trong Git. Cấu trúc mong muốn cho UIT-ViIC:

```text
data/
└── uit_viic/
    ├── train_data.json
    ├── val_data.json
    ├── test_data.json
    ├── train_clean.json
    ├── val_clean.json
    ├── test_clean.json
    ├── vocab.json
    ├── features_resnet50.pt
    ├── features_clip_vit_b32.pt
    ├── train-images/
    ├── public-test-images/
    └── images/
```

Cấu trúc tương tự cũng có thể dùng cho KTVIC tại `data/ktvic/`.

### Tải dữ liệu

`clean_annotations.py` có hàm `prepare_dataset(...)` để tải và sắp xếp dữ liệu UIT-ViIC hoặc KTVIC:

```powershell
python -c "from pathlib import Path; from src.clean_annotations import prepare_dataset; prepare_dataset('uit_viic', Path('data/uit_viic'))"
```

Hoặc:

```powershell
python -c "from pathlib import Path; from src.clean_annotations import prepare_dataset; prepare_dataset('ktvic', Path('data/ktvic'))"
```

Sau khi tải xong, làm sạch caption và tạo các file `_clean.json` bằng notebook `notebooks/eda_and_preprocess.ipynb`, hoặc gọi hàm với đường dẫn dataset tương ứng:

```powershell
python -c "from pathlib import Path; from src.clean_annotations import main; main(data_dir=Path('data/uit_viic'), output_dir=Path('data/uit_viic'))"
```

Quá trình làm sạch thực hiện:

- Chuẩn hóa Unicode và ký tự thường.
- Loại dấu câu và gộp khoảng trắng.
- Tách từ ghép bằng PyVi.
- Loại caption quá ngắn hoặc trùng lặp.
- Chia train/validation theo `image_id` để tránh rò rỉ ảnh.

### Tạo vocabulary

Chạy snippet sau khi đã có `train_clean.json`:

```powershell
python -c "import json; from pathlib import Path; from src.vocab import Vocabulary; d=Path('data/uit_viic'); data=json.load(open(d/'train_clean.json', encoding='utf-8')); caps=[a['caption'] for a in data['annotations']]; v=Vocabulary(freq_threshold=2); v.build_vocabulary(caps, pretokenized=True); v.save(d/'vocab.json')"
```

Thay `data/uit_viic` bằng `data/ktvic` nếu huấn luyện trên KTVIC.

## Trích xuất đặc trưng

Cấu hình mặc định huấn luyện bằng đặc trưng đã trích sẵn để giảm chi phí tính toán encoder.

Trích đặc trưng ResNet-50:

```powershell
python -c "from src.extract_features import extract_and_save_dataset_features; extract_and_save_dataset_features(json_paths=['data/uit_viic/train_clean.json','data/uit_viic/val_clean.json','data/uit_viic/test_clean.json'], image_dir='data/uit_viic/images', output_file='data/uit_viic/features_resnet50.pt', backbone_name='resnet50', batch_size=32)"
```

Trích đặc trưng CLIP ViT-B/32:

```powershell
python -c "from src.extract_features import extract_and_save_dataset_features; extract_and_save_dataset_features(json_paths=['data/uit_viic/train_clean.json','data/uit_viic/val_clean.json','data/uit_viic/test_clean.json'], image_dir='data/uit_viic/images', output_file='data/uit_viic/features_clip_vit_b32.pt', backbone_name='openai/clip-vit-base-patch32', batch_size=32)"
```

Tương tự, có thể thay các đường dẫn trên bằng thư mục `data/ktvic`.

## Huấn luyện

Lệnh huấn luyện luôn truyền model config và dataset config:

### UIT-ViIC

```powershell
python src/train.py --config configs/cnn_lstm_attention_config.yaml --dataset configs/datasets/uit_viic.yaml
python src/train.py --config configs/cnn_transformer_config.yaml --dataset configs/datasets/uit_viic.yaml
python src/train.py --config configs/cnn_lstm_baseline_config.yaml --dataset configs/datasets/uit_viic.yaml
python src/train.py --config configs/clip_lstm_attention_config.yaml --dataset configs/datasets/uit_viic.yaml
python src/train.py --config configs/clip_transformer_config.yaml --dataset configs/datasets/uit_viic.yaml
```

### KTVIC

```powershell
python src/train.py --config configs/cnn_lstm_attention_config.yaml --dataset configs/datasets/ktvic.yaml
python src/train.py --config configs/cnn_transformer_config.yaml --dataset configs/datasets/ktvic.yaml
python src/train.py --config configs/cnn_lstm_baseline_config.yaml --dataset configs/datasets/ktvic.yaml
python src/train.py --config configs/clip_lstm_attention_config.yaml --dataset configs/datasets/ktvic.yaml
python src/train.py --config configs/clip_transformer_config.yaml --dataset configs/datasets/ktvic.yaml
```

Có thể ghi loss theo chu kỳ bước huấn luyện:

```powershell
python src/train.py --config configs/cnn_lstm_attention_config.yaml --dataset configs/datasets/uit_viic.yaml --log_interval 100
```

Sau khi huấn luyện, checkpoint được lưu theo dataset và mô hình, ví dụ:

```text
checkpoints/
└── uit_viic/
    ├── cnn_lstm/
    │   ├── checkpoint.pth.tar
    │   ├── best_model.pth.tar
    │   ├── train_progress.json
    │   ├── train_steps.csv
    │   ├── train_epochs.csv
    │   └── loss_curve.png
    └── transformer/
        └── ...
```

## Đánh giá

Script đánh giá hiện hỗ trợ so sánh hai mô hình ResNet-50 + LSTM Attention và ResNet-50 + Transformer bằng Beam Search:

```powershell
python src/evaluate.py --cnn_lstm_ckpt checkpoints/uit_viic/cnn_lstm/best_model.pth.tar --transformer_ckpt checkpoints/uit_viic/transformer/best_model.pth.tar --test_json data/uit_viic/test_clean.json --vocab_path data/uit_viic/vocab.json --features_path data/uit_viic/features_resnet50.pt --beam_size 5
```

Đối với KTVIC:

```powershell
python src/evaluate.py --cnn_lstm_ckpt checkpoints/ktvic/cnn_lstm/best_model.pth.tar --transformer_ckpt checkpoints/ktvic/transformer/best_model.pth.tar --test_json data/ktvic/test_clean.json --vocab_path data/ktvic/vocab.json --features_path data/ktvic/features_resnet50.pt --beam_size 5
```

Bộ metric gồm:

- BLEU-1, BLEU-2, BLEU-3 và BLEU-4.
- CIDEr-D.
- ROUGE-L.

Các điểm được trả về theo thang 100 để theo sát quy ước của bộ công cụ đánh giá COCO và cấu hình early stopping.

## Sinh chú thích cho ảnh

Mô-đun `src/inference.py` cung cấp:

- `greedy_search(...)`: giải mã tham lam.
- `beam_search(...)`: giải mã Beam Search.
- `generate_caption(...)`: tạo một chuỗi caption cho ảnh thô hoặc feature map.

Ví dụ nạp vocabulary và đặc trưng đã trích sẵn:

```python
import torch
from src.vocab import Vocabulary
from src.inference import generate_caption

vocab = Vocabulary.from_json("data/uit_viic/vocab.json")
features = torch.load("data/uit_viic/features_resnet50.pt", map_location="cpu")

# feature của một ảnh cần có shape [49, 2048]
feature = next(iter(features.values())).unsqueeze(0)
```

Để chạy suy luận có checkpoint thực tế, nạp `Captioner` cùng decoder tương ứng bằng `load_checkpoint(...)`, sau đó truyền mô hình vào `generate_caption(...)`.

## Notebook

Các notebook hỗ trợ thực thi từng giai đoạn trong môi trường Jupyter/Kaggle:

```powershell
pip install jupyter
jupyter notebook
```

- `eda_and_preprocess.ipynb`: phân tích dữ liệu và tiền xử lý.
- `extract_features.ipynb`: trích đặc trưng.
- `train_lstm_baseline.ipynb`: huấn luyện LSTM cơ bản.
- `train_lstm_attention.ipynb`: huấn luyện LSTM Attention.
- `train_transformer.ipynb`: huấn luyện Transformer.
- `evaluation_comparision.ipynb`: so sánh kết quả các mô hình.