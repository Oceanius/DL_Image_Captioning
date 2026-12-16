"""Vẽ attention map theo từng từ cho LSTM + Bahdanau và Transformer decoder.

LSTM: trọng số alpha. Transformer: cross-attention của lớp cuối, trung bình các head.
Câu được sinh bằng đúng beam_search dùng khi đánh giá, rồi chạy lại để lấy attention.

Ví dụ:
python -m src.visualize_attention \
  --config configs/cnn_lstm_attention_config.yaml --dataset configs/datasets/uit_viic.yaml \
  --checkpoint checkpoints/uit_viic/cnn_lstm/best_model.pth.tar --num 8
"""
import argparse
import json
import math
import random
from contextlib import contextmanager
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

matplotlib.rcParams["pdf.fonttype"] = 42


@contextmanager
def capture_cross_attention(decoder, store):
    """Tạm ép lớp cross-attention cuối trả về trọng số (mặc định need_weights=False)."""
    mha = decoder.decoder.layers[-1].multihead_attn
    original = mha.forward

    def forward(*args, **kwargs):
        kwargs["need_weights"] = True
        kwargs["average_attn_weights"] = True
        output = original(*args, **kwargs)
        store.append(output[1][0, -1].detach().cpu())  # vị trí từ cuối -> [49]
        return output

    mha.forward = forward
    try:
        yield
    finally:
        mha.forward = original


def collect_attention(model, memory, token_ids, start_idx):
    """Trả về mảng [len(token_ids), 49]: hàng t là attention khi sinh token_ids[t]."""
    import torch

    decoder = model.decoder
    inputs = [start_idx] + list(token_ids[:-1])
    maps, captured = [], []
    with torch.no_grad():
        state = decoder.init_state(memory)
        is_transformer = "projected_memory" in state
        for token in inputs:
            current = torch.tensor([token], dtype=torch.long, device=memory.device)
            if is_transformer:
                with capture_cross_attention(decoder, captured):
                    _, state = decoder.step(current, state, memory)
                maps.append(captured[-1].float())
            else:
                _, state = decoder.step(current, state, memory)
                if "alpha" not in state:
                    raise ValueError("Mô hình này không có attention (LSTM baseline).")
                maps.append(state["alpha"][0].detach().cpu().float())
    return np.stack([m.numpy() for m in maps])


def plot_attention(image, words, attention, out_stem, cols=5):
    """Ảnh gốc + mỗi từ một heatmap. attention: [số từ, 49]."""
    rows = math.ceil((len(words) + 1) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(2.4 * cols, 2.4 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    axes.flat[0].imshow(image)
    axes.flat[0].set_title("Ảnh đầu vào", fontsize=11)

    for ax, word, weights in zip(list(axes.flat)[1:], words, attention):
        grid = weights.reshape(7, 7)
        # Chuẩn hóa riêng từng từ cho dễ nhìn; giá trị lớn nhất thật ghi trên tiêu đề
        norm = (grid - grid.min()) / (grid.max() - grid.min() + 1e-8)
        heat = Image.fromarray((norm * 255).astype(np.uint8)).resize(image.size, Image.BICUBIC)
        ax.imshow(image)
        ax.imshow(np.asarray(heat), cmap="jet", alpha=0.45, vmin=0, vmax=255)
        ax.set_title(f"{word} ({grid.max():.2f})", fontsize=11)

    fig.tight_layout()
    for suffix in (".png", ".pdf"):
        fig.savefig(f"{out_stem}{suffix}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def latex_escape(text):
    return "".join("\\" + c if c in "&%$#_{}" else c for c in text)


def build_model(cfg, vocab):
    import torch.nn as nn
    from src.models import Captioner, LSTM_Attention, TransformerCaptionDecoder

    d = cfg["model"]["decoder"]
    if "d_model" in d:
        decoder = TransformerCaptionDecoder(
            vocab_size=len(vocab), pad_idx=vocab.stoi["<pad>"], encoder_dim=d["encoder_dim"],
            d_model=d["d_model"], nhead=d["nhead"], num_layers=d["num_decoder_layers"],
            dim_feedforward=d["dim_feedforward"], dropout=d["dropout"])
    elif d["name"] == "lstm_attention":
        decoder = LSTM_Attention(
            vocab_size=len(vocab), embed_dim=d["embed_dim"], encoder_dim=d["encoder_dim"],
            decoder_dim=d["hidden_dim"], attention_dim=d["attention_dim"], dropout=d["dropout"])
    else:
        raise ValueError("Chỉ hỗ trợ lstm_attention và transformer_decoder.")
    return Captioner(encoder=nn.Identity(), decoder=decoder)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--image_ids", nargs="*", help="Chọn ảnh cụ thể trong tập test")
    parser.add_argument("--num", type=int, default=8, help="Số ảnh ngẫu nhiên nếu không chọn id")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out_dir", default="attention_maps")
    args = parser.parse_args()

    import torch
    from src.dataset import _resolve_image_path, get_transforms
    from src.extract_features import _get_clip_transform
    from src.inference import beam_search
    from src.utils import load_checkpoint, load_merged_config
    from src.vocab import Vocabulary

    cfg = load_merged_config(args.config, args.dataset)
    ds, gen = cfg["dataset"], cfg["generation"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    vocab = Vocabulary.load(ds["vocab_path"])

    model = build_model(cfg, vocab)
    load_checkpoint(args.checkpoint, model, device=device)
    model.to(device).eval()

    backbone = cfg["model"]["encoder"]["name"]
    is_clip = "clip" in backbone.lower()
    if is_clip:
        from src.models.clip_encoder import CLIPEncoder
        encoder, transform = CLIPEncoder(model_name=backbone), _get_clip_transform()
    else:
        from src.models.cnn import CNNEncoder
        encoder, transform = CNNEncoder(backbone=backbone), get_transforms()
    encoder.to(device).eval()

    with open(ds["test_json"], encoding="utf-8") as f:
        data = json.load(f)
    files = {str(i["id"]): i["file_name"] for i in data["images"]}
    refs = {}
    for ann in data["annotations"]:
        refs.setdefault(str(ann["image_id"]), []).append(ann["caption"].replace("_", " "))
    ids = args.image_ids or random.Random(args.seed).sample(sorted(files), min(args.num, len(files)))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    records, figures = [], []
    for image_id in ids:
        path = _resolve_image_path(Path(ds["image_dir"]), files[image_id], ds.get("image_dirs"))
        image = Image.open(path).convert("RGB")
        tensor = transform(image).unsqueeze(0).to(device)
        if is_clip:  # CLIP cắt giữa ảnh, nên hiển thị đúng vùng mô hình nhìn thấy
            side = min(image.size)
            left, top = (image.width - side) // 2, (image.height - side) // 2
            image = image.crop((left, top, left + side, top + side))

        with torch.no_grad():
            memory = encoder(tensor).half().float()  # giống đặc trưng float16 đã cache
        token_ids = beam_search(model, memory, vocab, beam_size=gen["num_beams"],
                                max_len=gen["max_len"], length_penalty=gen["length_penalty"])
        if not token_ids:
            print(f"Bỏ qua {image_id}: câu sinh ra rỗng")
            continue
        words = [vocab.itos[i].replace("_", " ") for i in token_ids]
        attention = collect_attention(model, memory, token_ids, vocab.stoi["<start>"])
        stem = f"attention_{image_id}"
        plot_attention(image, words, attention, out_dir / stem)

        caption = vocab.decode(token_ids)
        records.append({"image_id": image_id, "prediction": caption, "references": refs.get(image_id, [])})
        reference = refs.get(image_id, [""])[0]
        figures.append(
            "\\begin{figure*}[t]\n\\centering\n"
            f"\\includegraphics[width=\\textwidth,height=0.8\\textheight,keepaspectratio]{{{stem}.pdf}}\n"
            f"\\caption{{Attention map. Dự đoán: ``{latex_escape(caption)}''. "
            f"Tham chiếu: ``{latex_escape(reference)}''.}}\n"
            f"\\label{{fig:attn-{image_id}}}\n\\end{{figure*}}\n")
        print(f"{image_id}: {caption}")

    with open(out_dir / "captions.json", "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
    (out_dir / "attention_examples.tex").write_text("\n".join(figures), encoding="utf-8")
    print(f"Đã lưu vào {out_dir}/")


if __name__ == "__main__":
    main()
