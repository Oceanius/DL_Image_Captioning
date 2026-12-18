# Sinh mô tả ảnh tiếng Việt (Vietnamese Image Captioning)

Dự án nghiên cứu bài toán sinh câu mô tả tiếng Việt cho ảnh RGB theo kiến trúc
encoder–decoder. Mục tiêu là so sánh có hệ thống ảnh hưởng của **bộ dữ liệu**,
**bộ mã hóa thị giác** (ResNet-50 so với CLIP ViT-B/32) và **bộ giải mã**
(LSTM, LSTM + Bahdanau Attention, Transformer) trên ba bộ dữ liệu tiếng Việt:
UIT-ViIC, KTVIC và Flickr30k-Vi.

- Mã nguồn: repo này.
- Dữ liệu đã xử lý, feature cache, checkpoint, dự đoán và metric của mọi lần
  chạy: Hugging Face dataset
  [`Ares628/DL_Image_captioning`](https://huggingface.co/datasets/Ares628/DL_Image_captioning).
  **Đây là nguồn kết quả chính thức của dự án.**
- Môi trường thực nghiệm: Kaggle Notebook, GPU 2 × NVIDIA Tesla T4.

---

## 1. Cấu trúc thư mục

```text
DL_Image_Captioning/
├── app.py                      # Demo Streamlit: sinh caption + đọc bằng giọng nói (gTTS)
├── requirements.txt
├── configs/
│   ├── cnn_lstm_baseline_config.yaml     # ResNet-50 + LSTM (không attention)
│   ├── cnn_lstm_attention_config.yaml    # ResNet-50 + LSTM + Bahdanau Attention
│   ├── cnn_transformer_config.yaml       # ResNet-50 + Transformer decoder
│   ├── clip_lstm_attention_config.yaml   # CLIP ViT-B/32 + LSTM + Attention
│   ├── clip_transformer_config.yaml      # CLIP ViT-B/32 + Transformer decoder
│   └── datasets/
│       ├── uit_viic.yaml
│       ├── ktvic.yaml
│       └── flickr30k_vi.yaml
├── notebooks/                  # Quy trình chạy trên Kaggle (xem mục 5)
└── src/
    ├── clean_annotations.py    # Tải dữ liệu thô, làm sạch, tách từ (PyVi), chia split
    ├── vocab.py                # Vocabulary (ngưỡng tần suất 2)
    ├── dataset.py              # Dataset ảnh thô / feature cache, DataLoader
    ├── extract_features.py     # Trích xuất feature ResNet-50 / CLIP một lần
    ├── train.py                # Vòng lặp huấn luyện + early stopping
    ├── inference.py            # Greedy / beam search, đánh giá
    ├── metrics.py              # BLEU-1..4, CIDEr-D, ROUGE-L (theo pycocoevalcap)
    ├── evaluate.py             # So sánh nhanh hai checkpoint trên tập test
    ├── analysis.py             # Điểm theo ảnh, top/bottom ảnh, attention map
    └── models/
        ├── cnn.py                  # ResNet-50 encoder
        ├── clip_encoder.py         # CLIP ViT-B/32 encoder
        ├── lstm_baseline.py        # LSTM không attention
        ├── lstm_attention.py       # LSTM + Bahdanau Attention
        ├── transformer_decoder.py  # Transformer decoder + positional encodings
        └── captioner.py            # Ghép encoder và decoder
```

Thư mục `data/` và `checkpoints/` được tạo khi chạy và không được đưa lên git.

## 2. Mô hình

| Thành phần | Mô tả |
|---|---|
| **ResNet-50** | Pretrained ImageNet (torchvision), bỏ avgpool/FC, lấy lưới 7×7 từ `layer4` → 49 × 2048. Ảnh resize 224×224, chuẩn hóa ImageNet. |
| **CLIP ViT-B/32** | `openai/clip-vit-base-patch32`, lấy `last_hidden_state` bỏ token [CLS] → 49 × 768. Tiền xử lý: resize bicubic 224, center crop, chuẩn hóa CLIP. |
| **LSTM baseline** | Kiểu Show-and-Tell: trung bình 49 vector đặc trưng dùng để khởi tạo (h₀, c₀). Embedding 256, hidden 512, dropout 0.5. |
| **LSTM + Attention** | Kiểu Show-Attend-and-Tell: additive (Bahdanau) attention trên 49 vùng ảnh; embedding 256, hidden 512, attention 256, dropout 0.5; doubly stochastic attention regularization (α_c = 1). Tùy chọn 2-D learnable spatial positional encoding (`use_spatial_pos`). |
| **Transformer decoder** | 3 lớp, d_model 512, 8 head, FFN 1024, dropout 0.2; sinusoidal positional encoding cho từ, 2-D learnable spatial positional encoding cho lưới đặc trưng ảnh (đã chiếu về d_model). |

Bộ mã hóa luôn đóng băng; đặc trưng được trích xuất một lần và lưu dạng
float16 (feature cache). Mọi decoder dùng chung giao diện
`init_state / forward / step / reorder_state`, nhờ đó cùng chia sẻ mã greedy
search và beam search.

## 3. Dữ liệu

| Bộ dữ liệu | Train (ảnh / caption) | Val | Test | Từ vựng |
|---|---|---|---|---|
| UIT-ViIC | 2.689 / 13.429 | 923 / 4.613 | 231 / 1.155 | 819 |
| KTVIC | 3.393 / 16.958 | 376 / 1.879 | 558 / 2.790 | 1.710 |
| Flickr30k-Vi | 28.605 / 142.751 | 1.589 / 7.920 | 1.589 / 7.929 | 7.154 |

- **UIT-ViIC**: dùng split train/val/test gốc.
- **KTVIC**: không có tập val gốc, nên 10% ảnh của tập train gốc được tách làm
  val (theo `image_id`, seed 42). Tập test giữ nguyên.
- **Flickr30k-Vi**: nguồn
  [`ai-enthusiasm-community/Flickr30k`](https://huggingface.co/datasets/ai-enthusiasm-community/Flickr30k)
  (revision `236302145e61f12daaf86461703ad3bc94f814ef`, cột `caption_vi`, 31.783 ảnh).
  Split 90/5/5 theo ảnh (seed 42) do dự án tự tạo, **không phải split benchmark
  chính thức**. Dataset card khai báo giấy phép CC BY 4.0.

**Tiền xử lý caption** (`src/clean_annotations.py`): chuẩn hóa Unicode NFC →
chữ thường → bỏ dấu câu → gộp khoảng trắng; loại caption dưới 3 âm tiết và
caption trùng; giữ tối đa 5 caption/ảnh (ảnh train cần ít nhất 3 caption hợp
lệ); tách từ ghép bằng PyVi (ví dụ `cầu_thủ`). Vocabulary được xây từ tập
train với ngưỡng tần suất ≥ 2, cộng 4 token đặc biệt (`<pad>`, `<start>`,
`<end>`, `<unk>`). Độ dài chuỗi tối đa khi huấn luyện là 25 token (UIT-ViIC)
hoặc 30 token (KTVIC, Flickr30k-Vi), tính cả `<start>` và `<end>`.

## 4. Huấn luyện và đánh giá

| Thiết lập | Giá trị |
|---|---|
| Optimizer | AdamW, weight decay 1e-5, gradient clipping 5.0, batch size 64 |
| Learning rate | 4e-4 (LSTM), 3e-4 (Transformer) |
| Lịch learning rate | Cosine, warmup 1 epoch (LSTM-Att) / 2 epoch (Transformer), LR tối thiểu 5% LR ban đầu; LSTM baseline dùng LR cố định |
| Hàm mất mát | Cross-entropy, label smoothing 0.1 (không áp dụng cho LSTM baseline) |
| Số epoch | Tối đa 25, early stopping theo CIDEr trên val (greedy decoding), patience 5, min_delta 0.1 |
| Seed | 42 |
| Đánh giá test | Checkpoint tốt nhất trên val; beam search k = 5, length penalty 0.7, độ dài tối đa 25 |
| Metric | BLEU-1..4, CIDEr-D, ROUGE-L, thang 0–100 |

Metric được tính ở **mức âm tiết**: dấu `_` của từ ghép được bỏ ở cả câu dự
đoán lẫn câu tham chiếu trước khi chấm điểm.

## 5. Quy trình chạy (Kaggle)

Các notebook được thiết kế cho Kaggle (bật GPU và Internet). Cần thêm secret
`HF_TOKEN_Image_captioning` (hoặc `HF_TOKEN`) có quyền ghi. Mỗi notebook đọc
đầu vào từ Hugging Face và đẩy kết quả lên lại. Ở cell đầu tiên, chọn
`DATASET_NAME` (`uit_viic` / `ktvic` / `flickr30k_vi`) và, khi có,
`BACKBONE_TYPE` (`cnn` / `clip`).

| Thứ tự | Notebook | Đầu ra trên HF |
|---|---|---|
| 1 | `eda_and_preprocess.ipynb` | `{dataset}/processed/` |
| 2 | `extract_features.ipynb` | `{dataset}/features/features_{resnet50,clip_vit_b32}.pt` |
| 3 | `train_lstm_baseline.ipynb` | `{dataset}/checkpoints/lstm_baseline/` |
| 3 | `train_lstm_attention.ipynb` | `{dataset}/checkpoints/{cnn_lstm,clip_lstm_attention}/` |
| 3 | `train_transformer.ipynb` | `{dataset}/checkpoints/{transformer,clip_transformer}/` |
| 4 | `evaluation_comparision.ipynb` | `{dataset}/evaluation/` (ResNet), `{dataset}/evaluation_clip/` (CLIP) |
| – | `infer_single_image.ipynb` | Sinh caption cho một ảnh bằng checkpoint trên HF |

Biến thể ResNet-50 + LSTM-Attention có spatial positional encoding
(`cnn_lstm_spatial`) được huấn luyện bằng `cnn_lstm_attention_config.yaml` với
`model.decoder.use_spatial_pos: true`. Cấu hình thực tế của từng lần chạy được
lưu kèm checkpoint trên HF. Trong `evaluation/`, mô hình "CNN + LSTM Attention"
chính là `cnn_lstm_spatial`.

Mỗi thư mục checkpoint trên HF gồm: `best_model.pth.tar`, `checkpoint.pth.tar`,
file YAML cấu hình, `train_epochs.csv` / `train_steps.csv` /
`train_progress.json` (lịch sử huấn luyện, metric val theo epoch),
`loss_curve.png`, `test_metrics.json` và `test_predictions.{json,csv}`
(câu dự đoán kèm 5 câu tham chiếu cho từng ảnh test).

## 6. Chạy cục bộ

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install huggingface_hub datasets gdown streamlit gtts
```

Các gói ở dòng thứ hai chỉ cần cho việc tải dữ liệu (`huggingface_hub`,
`datasets`, `gdown`) và cho demo (`streamlit`, `gtts`).

Đặt dữ liệu đã xử lý từ HF (`{dataset}/processed/*`) vào `data/{dataset}/` và
feature cache vào cùng thư mục, rồi chạy:

```powershell
# Trích xuất feature (nếu chưa tải cache từ HF)
python -m src.extract_features --dataset-config configs/datasets/ktvic.yaml --backbone resnet50
python -m src.extract_features --dataset-config configs/datasets/ktvic.yaml --backbone clip

# Huấn luyện: ghép một model config với một dataset config
python -m src.train --config configs/clip_transformer_config.yaml --dataset configs/datasets/ktvic.yaml
```

Checkpoint và lịch sử huấn luyện được ghi vào
`checkpoints/{dataset}/{model}/`. Feature cache của train và val được nạp
toàn bộ vào RAM; cache ResNet-50 của Flickr30k-Vi khoảng 6,4 GB.

Demo web (cần một checkpoint, file `vocab.json` tương ứng, và mạng Internet cho gTTS):

```powershell
streamlit run app.py
```

## 7. Kết quả trên tập test

Beam search k = 5, thang 0–100. Số liệu lấy từ `test_metrics.json` trên HF.
Mỗi cấu hình chỉ chạy một lần (seed 42). Điểm tuyệt đối **không so sánh trực
tiếp được giữa các bộ dữ liệu**, vì tập test, câu tham chiếu và từ vựng khác nhau.

| Dataset | Encoder | Decoder | BLEU-1 | BLEU-4 | CIDEr | ROUGE-L |
|---|---|---|---|---|---|---|
| UIT-ViIC | ResNet-50 | LSTM baseline | 72.26 | 46.25 | 122.18 | 62.91 |
| | ResNet-50 | LSTM-Att | 72.79 | 43.47 | 116.50 | 62.11 |
| | ResNet-50 | LSTM-Att + spatial | 72.51 | 44.39 | 118.53 | 61.92 |
| | ResNet-50 | Transformer | 70.51 | 42.22 | 107.05 | 60.42 |
| | CLIP ViT-B/32 | LSTM-Att | 73.82 | **47.98** | 133.80 | 64.01 |
| | CLIP ViT-B/32 | Transformer | **73.87** | 47.27 | **137.20** | **64.20** |
| KTVIC | ResNet-50 | LSTM baseline | 65.09 | 32.30 | 90.52 | 51.11 |
| | ResNet-50 | LSTM-Att | 66.89 | 33.81 | 94.74 | 52.37 |
| | ResNet-50 | LSTM-Att + spatial | 68.40 | 34.68 | 98.69 | 53.50 |
| | ResNet-50 | Transformer | 67.69 | 34.54 | 88.78 | 53.01 |
| | CLIP ViT-B/32 | LSTM-Att | **70.73** | **39.46** | **109.32** | **57.08** |
| | CLIP ViT-B/32 | Transformer | 70.53 | 37.63 | 105.58 | 55.67 |
| Flickr30k-Vi | ResNet-50 | LSTM baseline | 63.66 | 32.73 | 61.94 | 49.08 |
| | ResNet-50 | LSTM-Att | 66.55 | 35.79 | 69.55 | 51.04 |
| | ResNet-50 | LSTM-Att + spatial | 67.43 | 36.47 | 69.33 | 51.11 |
| | ResNet-50 | Transformer | 65.83 | 35.60 | 68.08 | 50.42 |
| | CLIP ViT-B/32 | LSTM-Att | **73.34** | 43.55 | 85.19 | 56.46 |
| | CLIP ViT-B/32 | Transformer | 72.64 | **43.84** | **89.88** | **56.47** |

## 8. Giấy phép và trích dẫn dữ liệu

Hãy tuân thủ giấy phép và yêu cầu trích dẫn của từng bộ dữ liệu gốc
(UIT-ViIC, KTVIC, Flickr30k và bản tiếng Việt của
`ai-enthusiasm-community/Flickr30k`, khai báo CC BY 4.0) trước khi chia sẻ lại
dữ liệu đã tải.
