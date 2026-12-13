"""Top/bottom ảnh kèm attention map cho mô hình sinh chú thích (chỉ notebook đánh giá import file này)."""

import textwrap
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

SCORE_SCALE = 100.0


def _normalize(sentence: str) -> str:
    return " ".join(sentence.lower().split())


def per_image_scores(gts: Dict[str, List[str]], res: Dict[str, List[str]]) -> pd.DataFrame:
    """CIDEr, ROUGE-L từng ảnh. In: gts, res {image_id: [câu]}. Out: DataFrame (index=image_id; CIDEr, ROUGE-L, hyp_len, ref_len)."""
    from pycocoevalcap.cider.cider import Cider
    from pycocoevalcap.rouge.rouge import Rouge

    ids = list(gts.keys())
    missing = [i for i in ids if i not in res]
    if missing:
        raise ValueError(f"res thiếu {len(missing)} image_id có trong gts, ví dụ {missing[:3]}")

    g = {i: [_normalize(r) for r in gts[i]] for i in ids}
    h = {i: [_normalize(res[i][0])] for i in ids}

    _, cider = Cider().compute_score(g, h)
    _, rouge = Rouge().compute_score(g, h)

    return pd.DataFrame(
        {
            "CIDEr": np.asarray(cider, dtype=float) * SCORE_SCALE,
            "ROUGE-L": np.asarray(rouge, dtype=float) * SCORE_SCALE,
            "hyp_len": [len(h[i][0].split()) for i in ids],
            "ref_len": [float(np.mean([len(r.split()) for r in g[i]])) for i in ids],
        },
        index=pd.Index(ids, name="image_id"),
    )


def sanity_check_scores(
    scores: pd.DataFrame,
    reference_metrics: Mapping[str, float],
    tol: float = 0.5,
) -> Dict[str, Dict[str, Any]]:
    """So trung bình điểm từng ảnh với evaluate_all_metrics. In: scores, metrics. Out: dict theo metric (có cờ 'ok')."""
    out: Dict[str, Dict[str, Any]] = {}
    for key in ("CIDEr", "ROUGE-L"):
        mine = float(scores[key].mean())
        ref = float(reference_metrics[key])
        out[key] = {
            "trung_bình_từng_ảnh": round(mine, 3),
            "evaluate_all_metrics": round(ref, 3),
            "lệch": round(abs(mine - ref), 3),
            "ok": abs(mine - ref) <= tol,
        }
    return out


def rank_images(
    scores: pd.DataFrame,
    k: int = 20,
    by: str = "CIDEr",
    tiebreak: str = "ROUGE-L",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Chọn k ảnh điểm cao/thấp nhất. In: scores. Out: (top_k, bottom_k) DataFrame."""
    desc = scores.sort_values([by, tiebreak], ascending=[False, False], kind="mergesort")
    asc = scores.sort_values([by, tiebreak], ascending=[True, True], kind="mergesort")
    return desc.head(k), asc.head(k)


def feature_getter(dataset) -> Callable[[str], torch.Tensor]:
    """Tạo hàm lấy đặc trưng theo image_id. In: EvalDataset. Out: hàm image_id -> tensor [49, D]."""
    index = {image_id: k for k, image_id in enumerate(dataset.image_ids)}
    return lambda image_id: dataset[index[image_id]][0]


def _prepare_feature(feature: torch.Tensor, device: str) -> torch.Tensor:
    feat = feature.to(device).float()
    return feat.unsqueeze(0) if feat.dim() == 2 else feat


@torch.no_grad()
def generate_ids(
    model,
    feature: torch.Tensor,
    vocab,
    beam_size: int = 5,
    max_len: int = 25,
    length_penalty: float = 0.7,
    device: str = "cuda",
) -> List[int]:
    """Sinh caption bằng beam search (cùng mặc định với đánh giá). In: model, feature [49, D]. Out: list token id."""
    from src.inference import beam_search

    model = model.to(device).eval()
    memory = model.encode(_prepare_feature(feature, device))
    return beam_search(model, memory, vocab, beam_size=beam_size, max_len=max_len, length_penalty=length_penalty)


def ids_to_words(ids: Sequence[int], vocab) -> List[str]:
    """Token id sang từ hiển thị. In: ids, vocab. Out: list từ."""
    return [vocab.itos.get(int(i), "<unk>").replace("_", " ") for i in ids]


def _caption_tensor(ids: Sequence[int], vocab, device: str) -> torch.Tensor:
    seq = [vocab.stoi["<start>"]] + [int(i) for i in ids] + [vocab.stoi["<end>"]]
    return torch.tensor([seq], dtype=torch.long, device=device)


@torch.no_grad()
def lstm_attention_maps(model, feature: torch.Tensor, ids: Sequence[int], vocab, device: str = "cuda") -> torch.Tensor:
    """Attention alpha của LSTM cho từng từ trong câu. In: model, feature, ids. Out: tensor [n_từ, 49]."""
    model = model.to(device).eval()
    n = len(ids)
    if n == 0:
        return torch.zeros(0, 49)
    memory = model.encode(_prepare_feature(feature, device))
    _, alphas = model.decoder(memory, _caption_tensor(ids, vocab, device))
    if alphas is None:
        raise ValueError("Decoder này không trả alpha (vd LSTM_Baseline không có attention).")
    return alphas[0, :n].detach().cpu()


@torch.no_grad()
def transformer_cross_attention(
    model, feature: torch.Tensor, ids: Sequence[int], vocab, device: str = "cuda"
) -> torch.Tensor:
    """Cross-attention của Transformer theo layer/head cho từng từ. In: model, feature, ids. Out: tensor [layer, head, n_từ, 49]."""
    model = model.to(device).eval()
    n = len(ids)
    layers = model.decoder.decoder.layers
    if n == 0:
        return torch.zeros(len(layers), 1, 0, 49)

    store: Dict[int, torch.Tensor] = {}
    patched = []

    def make_wrapper(layer_idx: int, original: Callable):
        def wrapper(*args, **kwargs):
            kwargs["need_weights"] = True
            kwargs["average_attn_weights"] = False
            out, weights = original(*args, **kwargs)
            store[layer_idx] = weights.detach().cpu()
            return out, weights
        return wrapper

    try:
        for li, layer in enumerate(layers):
            mha = layer.multihead_attn
            mha.forward = make_wrapper(li, mha.forward)
            patched.append(mha)
        memory = model.encode(_prepare_feature(feature, device))
        model.decoder(memory, _caption_tensor(ids, vocab, device))
    finally:
        for mha in patched:
            if "forward" in mha.__dict__:
                del mha.forward

    if len(store) != len(layers) or any(w is None for w in store.values()):
        raise RuntimeError("Không lấy được cross-attention (phiên bản PyTorch có thể khác kỳ vọng).")
    stacked = torch.stack([store[i][0] for i in range(len(layers))], dim=0)
    return stacked[:, :, :n, :]


def load_image(
    file_name: str,
    search_dirs: Sequence[Any],
    coco_url: Optional[str] = None,
    cache_dir: Optional[Any] = None,
):
    """Mở ảnh từ thư mục hoặc tải từ coco_url. In: file_name, search_dirs. Out: PIL.Image RGB hoặc None."""
    from PIL import Image

    candidates = [Path(d) / file_name for d in search_dirs if file_name]
    if cache_dir is not None and file_name:
        candidates.append(Path(cache_dir) / Path(file_name).name)
    for path in candidates:
        if path.is_file():
            with Image.open(path) as im:
                return im.convert("RGB")
    if coco_url and cache_dir is not None:
        from urllib.request import urlretrieve
        target = Path(cache_dir) / Path(file_name).name
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            urlretrieve(coco_url, str(target))
            with Image.open(target) as im:
                return im.convert("RGB")
        except Exception:
            return None
    return None


def view_for_model(image, backbone: str = "cnn", size: int = 224):
    """Đưa ảnh về đúng khung mô hình đã thấy (cnn: resize vuông; clip: resize + center crop). In: PIL, backbone. Out: PIL size x size."""
    from PIL import Image

    if backbone == "clip":
        w, h = image.size
        scale = size / min(w, h)
        nw, nh = max(size, round(w * scale)), max(size, round(h * scale))
        image = image.resize((nw, nh), Image.BICUBIC)
        left, top = (nw - size) // 2, (nh - size) // 2
        return image.crop((left, top, left + size, top + size))
    return image.resize((size, size), Image.BILINEAR)


STOPWORDS_VI = {
    "một", "những", "các", "đang", "và", "của", "trên", "ở", "trong", "là", "có", "với", "gần", "bên", "cạnh",
    "dưới", "phía", "trước", "sau", "từ", "cho", "để", "đến", "vào", "ra", "lên", "xuống", "nhiều", "hai", "ba",
    "bốn", "nhau", "cùng", "rất", "khác", "này", "đó", "khi", "bằng", "giữa", "quanh", "xung quanh", "trong khi",
}


def pick_content_positions(
    words: Sequence[str],
    max_words: int = 4,
    stopwords: Optional[set] = None,
) -> List[int]:
    """Chọn vị trí các từ nội dung (bỏ từ chức năng). In: words, max_words. Out: list vị trí."""
    sw = STOPWORDS_VI if stopwords is None else stopwords
    cand = [i for i, w in enumerate(words) if w.lower() not in sw and not w.startswith("<")]
    if len(cand) <= max_words:
        return cand
    pick = np.unique(np.linspace(0, len(cand) - 1, max_words).round().astype(int))
    return [cand[k] for k in pick]


def _upsample_map(amap: torch.Tensor, grid: Tuple[int, int], size: int) -> np.ndarray:
    m = amap.detach().float().reshape(1, 1, grid[0], grid[1])
    m = F.interpolate(m, size=(size, size), mode="bilinear", align_corners=False)[0, 0]
    return m.numpy()


def plot_ranked_attention(
    samples: Sequence[Mapping[str, Any]],
    backbone: str = "cnn",
    title: str = "",
    grid: Tuple[int, int] = (7, 7),
    size: int = 224,
    max_words: int = 4,
    wrap: int = 70,
    save_path: Optional[Any] = None,
    show: bool = True,
    cmap: str = "jet",
    overlay_alpha: float = 0.5,
    dpi: int = 80,
):
    """Vẽ 1 hình, mỗi hàng: ảnh, attention từng từ, câu dự đoán, ground truth. In: samples (image, words, positions, maps, header, pred, refs). Out: file PNG."""
    import matplotlib.pyplot as plt

    n = len(samples)
    ratios = [1.0] + [1.0] * max_words + [2.8]
    n_cols = len(ratios)
    tile = 1.9
    fig_w = sum(ratios) * tile
    fig_h = n * 2.0 + 0.9
    fig = plt.figure(figsize=(fig_w, fig_h))
    gs = fig.add_gridspec(
        n, n_cols, width_ratios=ratios, hspace=0.3, wspace=0.05,
        left=0.005, right=0.995, top=1 - 0.7 / fig_h, bottom=0.003,
    )
    for r, s in enumerate(samples):
        img = s.get("image")
        view = np.asarray(view_for_model(img, backbone, size)) if img is not None else None

        ax = fig.add_subplot(gs[r, 0])
        ax.set_xticks([])
        ax.set_yticks([])
        if view is not None:
            ax.imshow(view)
        else:
            ax.text(0.5, 0.5, "không có ảnh", ha="center", va="center", fontsize=8, transform=ax.transAxes)

        positions = list(s.get("positions", []))[:max_words]
        for c in range(max_words):
            ax = fig.add_subplot(gs[r, 1 + c])
            ax.axis("off")
            if c >= len(positions) or view is None:
                continue
            p = positions[c]
            amap = s["maps"][p]
            heat = _upsample_map(amap, grid, size)
            ax.imshow(view)
            ax.imshow(heat / max(float(heat.max()), 1e-12), cmap=cmap, alpha=overlay_alpha, vmin=0, vmax=1)
            ax.set_title(s["words"][p], fontsize=9, pad=2)
            ax.text(0.5, 0.03, f"max={float(amap.max()):.2f}", transform=ax.transAxes, ha="center", va="bottom",
                    fontsize=7, color="white", bbox={"facecolor": "black", "alpha": 0.55, "pad": 1.5, "linewidth": 0})

        ax = fig.add_subplot(gs[r, 1 + max_words])
        ax.axis("off")
        ax.text(0.0, 1.0, s.get("header", ""), transform=ax.transAxes, ha="left", va="top", fontsize=9, fontweight="bold")
        body = "Dự đoán: " + textwrap.fill(str(s.get("pred", "")), wrap)
        for k, ref in enumerate(s.get("refs", []), start=1):
            body += f"\n\nGT{'' if len(s.get('refs', [])) == 1 else k}: " + textwrap.fill(str(ref), wrap)
        ax.text(0.0, 0.83, body, transform=ax.transAxes, ha="left", va="top", fontsize=8)

    if title:
        fig.suptitle(title, fontsize=12, x=0.01, y=1 - 0.12 / fig_h, ha="left", va="top")
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=dpi)
    if show:
        plt.show()
    plt.close(fig)
    return fig