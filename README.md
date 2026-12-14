# DL_Image_Captioning

Dự án huấn luyện mô hình sinh mô tả tiếng Việt cho ảnh (image captioning). Mã
nguồn hỗ trợ các bộ dữ liệu KTVIC, UIT-ViIC và Flickr30k tiếng Việt; các mô
hình dùng ResNet-50 hoặc CLIP ViT-B/32 làm bộ trích xuất đặc trưng, kết hợp với
decoder LSTM hoặc Transformer.

> Các lệnh bên dưới chạy từ thư mục gốc `DL_Image_Captioning` — thư mục chứa
> `requirements.txt`, `src/`, `configs/` và `notebooks/`.

## Nội dung dự án

| Thư mục/tệp | Mục đích |
|---|---|
| `src/` | Tiền xử lý dữ liệu, vocabulary, dataset, huấn luyện, suy luận và metrics |
| `src/models/` | CNN/CLIP encoder, LSTM, attention và Transformer decoder |
| `configs/` | Cấu hình mô hình và dataset |
| `notebooks/` | EDA, tiền xử lý, trích xuất feature, huấn luyện, so sánh và suy luận |
| `tests/` | Kiểm thử chuẩn bị Flickr30k tiếng Việt |
| `data/` | Dữ liệu, vocabulary và feature cache được tạo/tải về; không đóng gói sẵn |
| `checkpoints/` | Checkpoint, lịch sử huấn luyện và biểu đồ loss |

## Mô hình có sẵn

| File cấu hình | Encoder | Decoder |
|---|---|---|
| `configs/cnn_lstm_baseline_config.yaml` | ResNet-50 | LSTM baseline |
| `configs/cnn_lstm_attention_config.yaml` | ResNet-50 | LSTM Bahdanau Attention |
| `configs/cnn_transformer_config.yaml` | ResNet-50 | Transformer |
| `configs/clip_lstm_attention_config.yaml` | CLIP ViT-B/32 | LSTM Attention |
| `configs/clip_transformer_config.yaml` | CLIP ViT-B/32 | Transformer |

Các cấu hình dataset nằm trong `configs/datasets/`: `ktvic.yaml`,
`uit_viic.yaml` và `flickr30k_vi.yaml`.

## Cài đặt

Tạo môi trường Python rồi cài các thư viện:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Trên Windows, nếu PowerShell chặn kích hoạt môi trường, có thể gọi Python trong
môi trường bằng đường dẫn `.venv\Scripts\python.exe` thay vì kích hoạt.

PyTorch tự chọn thiết bị CUDA khi `torch.cuda.is_available()` trả về `True`;
nếu không, chương trình chạy trên CPU. Kiểm tra môi trường đang dùng:

```powershell
python -c "import sys, torch; print(sys.executable); print(torch.__version__); print('CUDA:', torch.cuda.is_available())"
```

Nếu cần GPU nhưng CUDA hiện `False`, cài lại PyTorch theo lệnh phù hợp với hệ
điều hành, GPU và driver từ trang hướng dẫn cài đặt chính thức của PyTorch.
Đảm bảo dùng cùng một Python/venv khi cài thư viện và chạy chương trình.

## Chuẩn bị dữ liệu

### Flickr30k tiếng Việt

Nguồn Hugging Face được dùng là
[ai-enthusiasm-community/Flickr30k](https://huggingface.co/datasets/ai-enthusiasm-community/Flickr30k).
Nguồn hiện cung cấp một split `train` với 31.783 ảnh. Script tạo split ở cấp
ảnh theo tỷ lệ mặc định 90%/5%/5%, seed 42; đây là split do dự án tạo, không
phải split benchmark chính thức. Tất cả caption của cùng một ảnh được giữ
trong cùng split.

Chuẩn bị dữ liệu từ thư mục gốc dự án:

```powershell
python -m src.prepare_flickr30k_vi --output-dir data/flickr30k_vi --seed 42
```

Script tải dữ liệu từ Hugging Face, chuẩn hóa và tách từ caption tiếng Việt,
lưu ảnh JPEG, tạo các JSON theo định dạng COCO, vocabulary từ tập train và
`dataset_manifest.json`. Tùy chọn:

```text
--validation-ratio 0.05
--test-ratio 0.05
--seed 42
--revision <revision>
```

Quá trình tải có thể mất thời gian và cần vài GB dung lượng đĩa. Nếu Hugging
Face cảnh báo request chưa xác thực, đó là cảnh báo giới hạn tải; có thể đặt
`HF_TOKEN` trong môi trường để xác thực và tăng giới hạn.

Kết quả nằm trong `data/flickr30k_vi/`:

```text
data/flickr30k_vi/
├── images/
├── train_clean.json
├── val_clean.json
├── test_clean.json
├── vocab.json
└── dataset_manifest.json
```

### KTVIC và UIT-ViIC

Dataset và checkpoint không được chứa trong ZIP. Cấu hình mặc định tìm dữ liệu
ở `data/ktvic/` hoặc `data/uit_viic/`. Hãy chuẩn bị các file `train_clean.json`,
`val_clean.json`, `test_clean.json`, `vocab.json` và ảnh theo đúng đường dẫn
trong YAML tương ứng. Mỗi JSON cần có `images` (ít nhất gồm `id`,
`file_name`) và `annotations` (gồm `image_id`, `caption`).

Notebook `notebooks/eda_and_preprocess.ipynb` mô tả quy trình khám phá và làm
sạch dữ liệu UIT-ViIC, tạo vocabulary và tải/lưu dữ liệu trên Hugging Face.
`src/clean_annotations.py` chứa pipeline chuẩn hóa caption, tách từ ghép tiếng
Việt và xử lý các split KTVIC/UIT-ViIC. Một số notebook được thiết kế để chạy
trên Kaggle; khi chạy local, cần tự đặt dữ liệu đúng đường dẫn hoặc cập nhật
`configs/datasets/ktvic.yaml` / `configs/datasets/uit_viic.yaml` cho phù hợp.

## Trích xuất đặc trưng ảnh

Trích xuất feature một lần trước khi train. Lệnh đọc ba JSON split từ dataset
YAML và lưu cache vào `features_dir` đã cấu hình.

ResNet-50:

```powershell
python -m src.extract_features --dataset-config configs/datasets/flickr30k_vi.yaml --backbone resnet50
```

CLIP ViT-B/32:

```powershell
python -m src.extract_features --dataset-config configs/datasets/flickr30k_vi.yaml --backbone clip
```

Tùy chọn CLI:

```text
--batch-size 32
--device auto
--output-file <đường-dẫn-cache.pt>
```

`--device auto` tự chọn CUDA nếu khả dụng. Cache ResNet có feature kích thước
49 × 2048 cho mỗi ảnh; cache CLIP có kích thước 49 × 768. Đổi backbone thì phải
trích xuất cache tương ứng với cấu hình mô hình.

Với Flickr30k, một cache ResNet có thể chiếm khoảng 6,4 GB trên đĩa. Trong
pipeline train, feature cache được nạp vào RAM cho tập train và validation;
do đó RAM sử dụng có thể cao hơn đáng kể dung lượng một file cache. Đảm bảo
máy còn đủ RAM và dung lượng đĩa trước khi chạy.

## Huấn luyện

Chọn cấu hình mô hình và cấu hình dataset tương ứng. Ví dụ CNN + LSTM Attention
trên Flickr30k tiếng Việt:

```powershell
python -m src.train --config configs/cnn_lstm_attention_config.yaml --dataset configs/datasets/flickr30k_vi.yaml
```

Ví dụ CLIP + LSTM Attention:

```powershell
python -m src.train --config configs/clip_lstm_attention_config.yaml --dataset configs/datasets/flickr30k_vi.yaml
```

Các lựa chọn decoder khác:

```powershell
python -m src.train --config configs/cnn_lstm_baseline_config.yaml --dataset configs/datasets/flickr30k_vi.yaml
python -m src.train --config configs/cnn_transformer_config.yaml --dataset configs/datasets/flickr30k_vi.yaml
python -m src.train --config configs/clip_transformer_config.yaml --dataset configs/datasets/flickr30k_vi.yaml
```

Trích xuất cache CLIP trước khi chọn một trong hai cấu hình CLIP. Thay đường
dẫn dataset YAML thành `configs/datasets/ktvic.yaml` hoặc
`configs/datasets/uit_viic.yaml` để dùng dataset tương ứng.

`num_epochs` trong YAML là số epoch tối đa. Huấn luyện có early stopping theo
metric cấu hình (mặc định theo dõi CIDEr với `patience: 5`), nên có thể dừng
trước số epoch tối đa. Sau mỗi epoch, chương trình đánh giá trên validation,
lưu checkpoint và cập nhật lịch sử trong thư mục `checkpoints/<dataset>/`.
Các artifact thường gặp:

- `checkpoint.pth.tar`: checkpoint của epoch gần nhất đã hoàn tất.
- `best_model.pth.tar`: checkpoint có metric validation tốt nhất.
- `train_progress.json`, `train_steps.csv`, `train_epochs.csv`: lịch sử train.
- `loss_curve.png`: biểu đồ loss.

Đóng cửa sổ biểu đồ sau khi được lưu để chương trình kết thúc và trả lại
PowerShell prompt. Không nên chạy hai tác vụ train/trích xuất feature cùng lúc
trên máy có GPU hoặc RAM hạn chế.

## Đánh giá và suy luận

`src/inference.py` cung cấp các hàm `generate_caption`,
`generate_captions_for_loader` và `evaluate_model`. Metric gồm BLEU-1..4,
CIDEr và ROUGE-L; quá trình train dùng validation để theo dõi metric.

Các notebook phục vụ thao tác theo quy trình:

- `notebooks/evaluation_comparision.ipynb`: so sánh mô hình và phân tích kết
  quả; một số phần phụ thuộc vào dữ liệu/checkpoint đã chuẩn bị.
- `notebooks/infer_single_image.ipynb`: demo sinh caption cho một ảnh theo
  luồng Kaggle/Hugging Face được cấu hình trong notebook.
- `src/analysis.py`: tiện ích phân tích điểm theo ảnh và trực quan hóa attention
  map cho mô hình có attention.

Các notebook suy luận/đánh giá có thể cần cập nhật dataset, đường dẫn và
checkpoint cho môi trường của bạn. Dự án hiện không kèm giao diện web hay một
CLI riêng để suy luận một ảnh bất kỳ.

## Kiểm thử

Chạy các kiểm thử chuẩn bị Flickr:

```powershell
python -m unittest tests.test_prepare_flickr30k_vi -v
```

Kiểm tra cú pháp các module:

```powershell
python -m compileall -q src tests
```

## Xử lý sự cố thường gặp

- **Không tìm thấy `requirements.txt`:** chuyển vào thư mục
  `DL_Image_Captioning` bên trong ZIP rồi chạy lệnh cài đặt.
- **Thiếu JSON, vocabulary hoặc ảnh:** kiểm tra dữ liệu đã chuẩn bị xong và
  đường dẫn trong dataset YAML có khớp thư mục làm việc không.
- **Thiếu feature cache:** chạy `src.extract_features` với đúng YAML và
  backbone trước khi huấn luyện. CLIP yêu cầu cache CLIP.
- **CUDA báo `False`:** kiểm tra đúng Python đang chạy, phiên bản PyTorch
  CUDA và driver; chương trình sẽ fallback sang CPU nếu CUDA không khả dụng.
- **RAM gần đầy:** feature cache được nạp vào RAM; đóng các tiến trình không
  cần thiết hoặc dùng dataset/cache nhỏ hơn.
- **Train dừng sớm:** kiểm tra log `Early stopping triggered`; đây thường là
  hành vi theo cấu hình early stopping, không phải crash.

## Giấy phép dữ liệu

Theo dataset card, nguồn Flickr30k tiếng Việt khai báo CC BY 4.0. Hãy xem
[dataset card](https://huggingface.co/datasets/ai-enthusiasm-community/Flickr30k)
và thực hiện yêu cầu ghi công/điều khoản trước khi chia sẻ dữ liệu đã tải.
