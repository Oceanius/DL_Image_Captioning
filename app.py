import io
import os
import sys
from pathlib import Path

import streamlit as st
import torch
from gtts import gTTS
from PIL import Image
from torchvision import transforms

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.inference import generate_caption
from src.models.captioner import Captioner
from src.models.cnn import CNNEncoder
from src.models.lstm_attention import LSTM_Attention
from src.models.lstm_baseline import LSTM_Baseline
from src.utils import load_merged_config
from src.vocab import Vocabulary

# ==============================================================================
# CẤU HÌNH TRANG WEB
# ==============================================================================
st.set_page_config(
    page_title="Trợ lý Thị giác Tiếng Việt - VNU UET",
    page_icon="👁️",
    layout="wide",
)

st.title("👁️ Hệ thống Chú thích Ảnh Tiếng Việt & Trợ lý Người Khiếm thị")
st.caption("Đồ án Deep Learning — VNU University of Engineering and Technology (UET)")


# ==============================================================================
# HÀM TỰ ĐỘNG KHỞI TẠO MÔ HÌNH TỪ CONFIG YAML & CHECKPOINT
# ==============================================================================
@st.cache_resource
def load_vocab(vocab_path: str) -> Vocabulary:
    if hasattr(Vocabulary, "from_json"):
        return Vocabulary.from_json(vocab_path)
    return Vocabulary.load(vocab_path)


@st.cache_resource
def load_model(config_path: str, checkpoint_path: str, vocab_path: str, device_str: str):
    device = torch.device(device_str if (device_str == "cuda" and torch.cuda.is_available()) else "cpu")

    cfg = load_merged_config(config_path, None)
    vocab = load_vocab(vocab_path)
    vocab_size = len(vocab)
    pad_idx = vocab.stoi["<pad>"]

    # 1. Khởi tạo Encoder nhận ảnh thô [1, 3, H, W] cho Web Demo
    enc_cfg = cfg["model"]["encoder"]
    backbone_name = enc_cfg.get("name", enc_cfg.get("backbone", "resnet50"))
    if "clip" in str(backbone_name).lower():
        from src.models.clip_encoder import CLIPEncoder
        encoder = CLIPEncoder()
    else:
        encoder = CNNEncoder(backbone=backbone_name, pretrained=True)

    # 2. Khởi tạo Decoder khớp chính xác với kiến trúc trong file config
    dec_cfg = cfg["model"]["decoder"]
    if "d_model" in dec_cfg:
        from src.models.transformer_decoder import TransformerCaptionDecoder
        decoder = TransformerCaptionDecoder(
            vocab_size=vocab_size,
            pad_idx=pad_idx,
            encoder_dim=dec_cfg.get("encoder_dim", 2048),
            d_model=dec_cfg["d_model"],
            nhead=dec_cfg["nhead"],
            num_layers=dec_cfg.get("num_decoder_layers", 3),
            dim_feedforward=dec_cfg.get("dim_feedforward", 1024),
            dropout=dec_cfg.get("dropout", 0.2),
            use_spatial_pos=bool(dec_cfg.get("use_spatial_pos", False)),
            spatial_grid=tuple(enc_cfg.get("spatial_grid", (7, 7))),
        )
    elif dec_cfg.get("name") == "lstm_baseline":
        decoder = LSTM_Baseline(
            vocab_size=vocab_size,
            embed_dim=dec_cfg["embed_dim"],
            encoder_dim=dec_cfg["encoder_dim"],
            decoder_dim=dec_cfg["hidden_dim"],
            dropout=dec_cfg["dropout"],
        )
    else:
        decoder = LSTM_Attention(
            vocab_size=vocab_size,
            embed_dim=dec_cfg["embed_dim"],
            encoder_dim=dec_cfg["encoder_dim"],
            decoder_dim=dec_cfg["hidden_dim"],
            attention_dim=dec_cfg["attention_dim"],
            dropout=dec_cfg["dropout"],
            use_spatial_pos=bool(dec_cfg.get("use_spatial_pos", False)),
            spatial_grid=tuple(enc_cfg.get("spatial_grid", (7, 7))),
        )

    model = Captioner(
        encoder=encoder,
        decoder=decoder,
        freeze_encoder=enc_cfg.get("freeze", True),
    )

    # 3. Nạp trọng số checkpoint (strict=False để tương thích cả checkpoint train từ pre-extracted features)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state_dict, strict=False)
    model.to(device).eval()
    return model


def get_image_transform(image_size: int = 224):
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])


def text_to_speech_vi(text: str) -> bytes:
    tts = gTTS(text=text, lang="vi", slow=False)
    audio_fp = io.BytesIO()
    tts.write_to_fp(audio_fp)
    audio_fp.seek(0)
    return audio_fp.read()


# ==============================================================================
# THANH BÊN (SIDEBAR) — TỰ ĐỘNG QUÉT CONFIG & CẤU HÌNH THAM SỐ
# ==============================================================================
with st.sidebar:
    st.header("⚙️ Cấu hình Mô hình")

    # Tự động tìm tất cả file .yaml trong thư mục configs/
    config_files = sorted([str(p.relative_to(PROJECT_ROOT)) for p in (PROJECT_ROOT / "configs").rglob("*.yaml")])
    if config_files:
        config_path = st.selectbox("Chọn file cấu hình (Config YAML):", options=config_files)
    else:
        config_path = st.text_input("Đường dẫn Config YAML:", value="configs/transformer.yaml")

    vocab_path = st.text_input("Đường dẫn từ điển (vocab.json):", value="data/vocab.json")
    ckpt_path = st.text_input("Đường dẫn Checkpoint (.pth / .pth.tar):", value="checkpoints/model_best.pth.tar")

    st.divider()
    st.header("🧠 Thuật toán Sinh câu")
    decode_method = st.radio(
        "Chiến lược giải mã:",
        options=["beam", "greedy"],
        format_func=lambda x: "Beam Search (Chính xác cao)" if x == "beam" else "Greedy Search (Nhanh)",
    )

    beam_size = 5
    length_penalty = 0.7
    if decode_method == "beam":
        beam_size = st.slider("Beam Size (k)", min_value=2, max_value=10, value=5)
        length_penalty = st.slider("Length Penalty (α)", min_value=0.1, max_value=1.5, value=0.7, step=0.1)

    max_len = st.slider("Độ dài câu tối đa", min_value=10, max_value=40, value=25)
    enable_tts = st.checkbox("🔊 Đọc thành tiếng (Hỗ trợ người khiếm thị)", value=True)


# ==============================================================================
# GIAO DIỆN CHÍNH (2 CỘT: ẢNH ĐẦU VÀO & KẾT QUẢ MÔ TẢ)
# ==============================================================================
col1, col2 = st.columns([1, 1], gap="large")

with col1:
    st.subheader("1. Tải ảnh lên hoặc Chụp trực tiếp")
    input_mode = st.tabs(["📁 Chọn ảnh từ máy", "📷 Chụp qua Webcam"])

    uploaded_image = None
    with input_mode[0]:
        file = st.file_uploader("Hỗ trợ định dạng JPG, JPEG, PNG", type=["jpg", "jpeg", "png"])
        if file is not None:
            uploaded_image = Image.open(file).convert("RGB")

    with input_mode[1]:
        cam_file = st.camera_input("Chụp ảnh môi trường xung quanh")
        if cam_file is not None:
            uploaded_image = Image.open(cam_file).convert("RGB")

    if uploaded_image is not None:
        st.image(uploaded_image, caption="Ảnh đầu vào", use_container_width=True)

with col2:
    st.subheader("2. Kết quả Mô tả Tiếng Việt")

    if uploaded_image is None:
        st.info("👈 Vui lòng tải lên một bức ảnh ở cột bên trái để bắt đầu.")
    else:
        if st.button("🚀 Sinh câu mô tả", type="primary", use_container_width=True):
            if not Path(config_path).exists():
                st.error(f"Không tìm thấy file cấu hình tại: `{config_path}`")
            elif not Path(vocab_path).exists():
                st.error(f"Không tìm thấy file từ điển tại: `{vocab_path}`")
            elif not Path(ckpt_path).exists():
                st.warning(
                    f"Chưa tìm thấy file trọng số tại `{ckpt_path}`. "
                    "Vui lòng tải file checkpoint của nhóm vào đúng đường dẫn trên."
                )
            else:
                try:
                    with st.spinner("Đang phân tích hình ảnh và sinh câu tiếng Việt..."):
                        vocab = load_vocab(vocab_path)
                        device_str = "cuda" if torch.cuda.is_available() else "cpu"
                        model = load_model(config_path, ckpt_path, vocab_path, device_str)

                        transform = get_image_transform(224)
                        img_tensor = transform(uploaded_image).unsqueeze(0)  # [1, 3, 224, 224]

                        caption = generate_caption(
                            model=model,
                            image_or_feature=img_tensor,
                            vocab=vocab,
                            method=decode_method,
                            beam_size=beam_size,
                            max_len=max_len,
                            length_penalty=length_penalty,
                            device=device_str,
                        )

                        # Đổi dấu gạch dưới của pyvi thành khoảng trắng cho tự nhiên
                        clean_caption = caption.replace("_", " ").strip()

                        st.success("**Câu mô tả được sinh ra:**")
                        st.markdown(f"### 💬 *\"{clean_caption.capitalize()}.\"*")

                        if enable_tts and clean_caption:
                            try:
                                audio_bytes = text_to_speech_vi(clean_caption)
                                st.audio(audio_bytes, format="audio/mp3", autoplay=True)
                            except Exception as e:
                                st.caption(f"Không thể phát âm thanh (cần kết nối mạng cho gTTS): {e}")
                except Exception as e:
                    st.error(f"Lỗi khi chạy mô hình: {e}")