"""
Gồm 4 nhóm chức năng:
    1. Điểm từng ảnh (CIDEr, ROUGE-L), chia nhóm theo độ dài tham chiếu, top-bottom,
       so sánh cặp bằng bootstrap.
    2. Chọn ví dụ minh họa (tốt / kém / hai mô hình chênh nhau nhiều nhất / ngẫu nhiên).
    3. Trích attention: LSTM (alpha) và Transformer (cross-attention theo từng layer, từng head).
    4. Vẽ bản đồ attention chồng lên ảnh và thống kê attention tổng hợp.
"""

import math
import random
import re
import unicodedata
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F


SCORE_SCALE = 100.0  # cùng thang với src/metrics.py

def _normalize(sentence: str) -> str:
    return " ".join(sentence.lower().split())


def per_image_scores(gts: Dict[str, List[str]], res: Dict[str, List[str]]) -> pd.DataFrame:
    """
    Tính CIDEr và ROUGE-L cho TỪNG ảnh (src/metrics.py chỉ trả trung bình toàn tập).

    Dùng lớp Cider/Rouge của pycocoevalcap (cùng công thức mà metrics.py bám theo). IDF của CIDEr được tính
    trên TOÀN BỘ tập gts truyền vào, nên điểm từng ảnh so sánh được với CIDEr trung bình của tập đó.
    Hãy chạy sanity_check_scores() để chắc chắn trung bình khớp với evaluate_all_metrics.

    Input:
        gts, res: định dạng chuẩn của dự án.
    Output:
        pd.DataFrame (index = image_id) gồm các cột:
            CIDEr, ROUGE-L (thang 100), hyp_len (độ dài câu dự đoán), ref_len (độ dài tham chiếu trung bình), đều theo âm tiết.
    """
    from pycocoevalcap.cider.cider import Cider
    from pycocoevalcap.rouge.rouge import Rouge

    ids = list(gts.keys())
    missing = [i for i in ids if i not in res]
    if missing:
        raise ValueError(f"res thiếu {len(missing)} image_id có trong gts, ví dụ {missing[:3]}")

    g = {i: [_normalize(r) for r in gts[i]] for i in ids}
    h = {i: [_normalize(res[i][0])] for i in ids}

    _, cider = Cider().compute_score(g, h)   # thứ tự theo gts.keys()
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
) -> Dict[str, Dict[str, float]]:
    """
    So trung bình điểm từng ảnh với kết quả của evaluate_all_metrics (cùng thang 100).
    Nếu 'ok' = False nghĩa là hai cách tính lệch nhau, KHÔNG nên tin các bảng chia nhóm.
    """
    out: Dict[str, Dict[str, float]] = {}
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


def bootstrap_ci(
    values: Sequence[float],
    n_boot: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
) -> Tuple[float, float]:
    """Khoảng tin cậy (percentile bootstrap) của TRUNG BÌNH. Trả (thấp, cao)."""
    v = np.asarray(values, dtype=float)
    if len(v) == 0:
        return float("nan"), float("nan")
    if len(v) == 1:
        return float(v[0]), float(v[0])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    means = v[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def paired_bootstrap_diff(
    score_a: pd.Series,
    score_b: pd.Series,
    n_boot: int = 2000,
    seed: int = 0,
) -> Dict[str, float]:
    """
    So sánh CẶP hai mô hình trên cùng tập ảnh: chênh lệch trung bình (B - A) và khoảng tin cậy 95%.
    Nếu khoảng tin cậy chứa 0 thì chênh lệch chưa đủ chắc chắn (có thể chỉ là nhiễu).
    """
    common = score_a.index.intersection(score_b.index)
    diff = (score_b.loc[common] - score_a.loc[common]).to_numpy(dtype=float)
    lo, hi = bootstrap_ci(diff, n_boot=n_boot, seed=seed)
    return {
        "n": int(len(diff)),
        "chênh_lệch_TB (B-A)": float(diff.mean()),
        "CI95_thấp": lo,
        "CI95_cao": hi,
        "B_tốt_hơn_A_ ở_%_ảnh": float((diff > 0).mean() * 100),
    }


# ------------------------------- chia nhóm ------------------------------------

def length_buckets(
    scores: pd.DataFrame,
    n_bins: int = 3,
    names: Sequence[str] = ("Ngắn", "Vừa", "Dài"),
) -> "OrderedDict[str, List[str]]":
    """
    Chia ảnh thành n_bins nhóm theo độ dài TRUNG BÌNH của các câu tham chiếu (tertile mặc định, số ảnh gần đều nhau).
    Cột ref_len lấy từ per_image_scores (độ dài theo âm tiết).
    """
    lens = scores["ref_len"]
    codes = pd.qcut(lens, q=n_bins, duplicates="drop", labels=False)
    groups: "OrderedDict[str, List[str]]" = OrderedDict()
    for b in sorted(pd.unique(codes.dropna())):
        ids = lens.index[codes == b].tolist()
        lo, hi = lens.loc[ids].min(), lens.loc[ids].max()
        prefix = names[int(b)] if len(names) == n_bins and int(b) < len(names) else f"Nhóm {int(b) + 1}"
        groups[f"{prefix} ({lo:.1f}-{hi:.1f} âm tiết)"] = ids
    return groups


def _bleu4_subset(gts: Dict[str, List[str]], res: Dict[str, List[str]], ids: Sequence[str]) -> float:
    try:
        from src.metrics import compute_bleu
        return float(compute_bleu({i: gts[i] for i in ids}, {i: res[i] for i in ids})["BLEU-4"])
    except Exception:
        return float("nan")


def group_summary(
    scores: pd.DataFrame,
    groups: Mapping[str, Sequence[str]],
    gts: Optional[Dict[str, List[str]]] = None,
    res: Optional[Dict[str, List[str]]] = None,
    min_n: int = 30,
    n_boot: int = 1000,
    seed: int = 0,
) -> pd.DataFrame:
    """
    Bảng điểm theo nhóm: số ảnh, CIDEr (kèm CI 95% bootstrap), ROUGE-L, BLEU-4 (corpus-level trên nhóm, nếu truyền gts/res),
    độ dài dự đoán và tham chiếu trung bình. CIDEr/ROUGE-L là TRUNG BÌNH điểm từng ảnh (IDF tính trên toàn tập test).
    """
    rows = []
    for name, ids in groups.items():
        ids = [i for i in ids if i in scores.index]
        if not ids:
            continue
        sub = scores.loc[ids]
        lo, hi = bootstrap_ci(sub["CIDEr"].to_numpy(), n_boot=n_boot, seed=seed)
        row = {
            "nhóm": name,
            "n": len(ids),
            "CIDEr": float(sub["CIDEr"].mean()),
            "CIDEr_CI_thấp": lo,
            "CIDEr_CI_cao": hi,
            "ROUGE-L": float(sub["ROUGE-L"].mean()),
            "độ_dài_dự_đoán": float(sub["hyp_len"].mean()),
            "độ_dài_tham_chiếu": float(sub["ref_len"].mean()),
        }
        if gts is not None and res is not None:
            row["BLEU-4"] = _bleu4_subset(gts, res, ids)
        row["ghi_chú"] = f"n<{min_n}: kém tin cậy" if len(ids) < min_n else ""
        rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------ top / bottom ----------------------------------

def rank_images(
    scores: pd.DataFrame,
    k: int = 20,
    by: str = "CIDEr",
    tiebreak: str = "ROUGE-L",
    bottom_mode: str = "lowest",
    seed: int = 0,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Trả (top_k, bottom_k) theo điểm `by`, hòa thì xét `tiebreak`.

    bottom_mode:
        "lowest": k ảnh thấp nhất (thường có rất nhiều ảnh điểm 0 hòa nhau, tiebreak chỉ gỡ được phần nào).
        "random_decile": chọn ngẫu nhiên k ảnh trong 10% thấp nhất (đại diện hơn cho nhóm kém).
    """
    if bottom_mode not in ("lowest", "random_decile"):
        raise ValueError("bottom_mode phải là 'lowest' hoặc 'random_decile'")
    desc = scores.sort_values([by, tiebreak], ascending=[False, False], kind="mergesort")
    asc = scores.sort_values([by, tiebreak], ascending=[True, True], kind="mergesort")
    top = desc.head(k)
    if bottom_mode == "lowest":
        bottom = asc.head(k)
    else:
        pool = asc.head(max(k, int(len(scores) * 0.1)))
        bottom = pool.sample(n=min(k, len(pool)), random_state=seed).sort_values(
            [by, tiebreak], ascending=[True, True], kind="mergesort"
        )
    return top, bottom


def rank_by_difference(
    score_a: pd.Series,
    score_b: pd.Series,
    k: int = 20,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Trả (B hơn A nhiều nhất, A hơn B nhiều nhất): các ảnh mà hai mô hình khác nhau nhiều nhất.
    Mỗi bảng có cột a, b, diff = b - a.
    """
    common = score_a.index.intersection(score_b.index)
    df = pd.DataFrame({"a": score_a.loc[common], "b": score_b.loc[common]})
    df["diff"] = df["b"] - df["a"]
    ordered = df.sort_values("diff", ascending=False, kind="mergesort")
    return ordered.head(k), ordered.tail(k).iloc[::-1]


def examples_table(
    ids: Sequence[str],
    gts: Dict[str, List[str]],
    preds: Mapping[str, Mapping[str, List[str]]],
    scores: Mapping[str, pd.DataFrame],
    meta: Optional[Mapping[str, Mapping[str, Any]]] = None,
    n_refs: int = 2,
) -> pd.DataFrame:
    """Bảng chi tiết cho danh sách ảnh: tên file, dự đoán + CIDEr của từng mô hình, vài câu tham chiếu."""
    rows = []
    for i in ids:
        row: Dict[str, Any] = {"image_id": i, "file_name": (meta or {}).get(i, {}).get("file_name", "")}
        for name in preds:
            row[f"dự_đoán | {name}"] = preds[name][i][0]
            row[f"CIDEr | {name}"] = round(float(scores[name].loc[i, "CIDEr"]), 2)
        row["tham_chiếu"] = " | ".join(gts[i][:n_refs])
        rows.append(row)
    return pd.DataFrame(rows)


def slug(text: str) -> str:
    """Tên file an toàn từ tiếng Việt (bỏ dấu, đ -> d, ký tự lạ -> '_')."""
    text = unicodedata.normalize("NFKD", text.replace("đ", "d").replace("Đ", "D"))
    text = "".join(c for c in text if not unicodedata.combining(c))
    return re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_").lower()


def select_examples(
    score_a: pd.Series,
    score_b: Optional[pd.Series] = None,
    n_good: int = 2,
    n_bad: int = 2,
    n_b_better: int = 2,
    n_a_better: int = 1,
    n_random: int = 2,
    seed: int = 42,
    names: Tuple[str, str] = ("A", "B"),
) -> "OrderedDict[str, List[str]]":
    """
    Chọn ví dụ để vẽ attention, tránh chỉ chọn ví dụ đẹp:
        - điểm cao nhất (trung bình hai mô hình nếu có score_b),
        - kém: chọn NGẪU NHIÊN trong 10% thấp nhất (nhiều ảnh điểm 0 hòa nhau nên không lấy "thấp nhất tuyệt đối"),
        - B hơn A nhiều nhất / A hơn B nhiều nhất (khi có score_b), để trình bày cả trường hợp mô hình mới thua,
        - ngẫu nhiên (seed cố định) để không bị coi là chọn lọc.
    Mỗi ảnh chỉ xuất hiện ở một nhóm.
    """
    rng = random.Random(seed)
    idx = list(score_a.index)
    if score_b is not None:
        b = score_b.reindex(score_a.index)
        mean = (score_a + b) / 2.0
        diff = b - score_a
    else:
        mean, diff = score_a, None

    used: set = set()
    out: "OrderedDict[str, List[str]]" = OrderedDict()

    def take(candidates: Sequence[str], n: int) -> List[str]:
        picked: List[str] = []
        for c in candidates:
            if len(picked) >= n:
                break
            if c not in used:
                picked.append(c)
                used.add(c)
        return picked

    out["Điểm cao nhất"] = take(list(mean.sort_values(ascending=False, kind="mergesort").index), n_good)

    k_low = max(n_bad * 5, int(len(mean) * 0.1))
    low_pool = list(mean.sort_values(kind="mergesort").index[:k_low])
    rng.shuffle(low_pool)
    out["Điểm thấp (ngẫu nhiên trong 10% thấp nhất)"] = take(low_pool, n_bad)

    if diff is not None:
        order = list(diff.sort_values(ascending=False, kind="mergesort").index)
        out[f"{names[1]} hơn {names[0]} nhiều nhất"] = take(order, n_b_better)
        out[f"{names[0]} hơn {names[1]} nhiều nhất"] = take(order[::-1], n_a_better)

    rest = [i for i in idx if i not in used]
    rng.shuffle(rest)
    out["Ngẫu nhiên"] = take(rest, n_random)
    return out



def checkpoint_has_spatial(ckpt_path: Any) -> bool:
    """True nếu checkpoint có trọng số spatial_pos.* (dùng để dựng decoder khớp checkpoint, tránh lỗi unexpected/missing keys)."""
    ck = torch.load(str(ckpt_path), map_location="cpu")
    state = ck.get("model_state_dict") or ck.get("state_dict") or ck
    return any("spatial_pos" in key for key in state.keys())


def load_lstm_captioner(
    ckpt_path: Any,
    vocab_size: int,
    dec_cfg: Mapping[str, Any],
    device: str = "cuda",
    spatial_grid: Tuple[int, int] = (7, 7),
):
    """
    Dựng Captioner(LSTM_Attention) từ cấu hình decoder và nạp checkpoint. Cờ use_spatial_pos tự suy ra từ checkpoint.
    Chỉ truyền use_spatial_pos/spatial_grid khi checkpoint có spatial, nên checkpoint không-spatial vẫn nạp được
    kể cả khi lstm_attention.py trên repo là bản cũ.
    """
    from src.models import Captioner, LSTM_Attention
    from src.utils import load_checkpoint

    kwargs: Dict[str, Any] = {}
    if checkpoint_has_spatial(ckpt_path):
        kwargs = {"use_spatial_pos": True, "spatial_grid": tuple(spatial_grid)}
    decoder = LSTM_Attention(
        vocab_size=vocab_size,
        embed_dim=dec_cfg["embed_dim"],
        encoder_dim=dec_cfg["encoder_dim"],
        decoder_dim=dec_cfg["hidden_dim"],
        attention_dim=dec_cfg["attention_dim"],
        dropout=dec_cfg.get("dropout", 0.5),
        **kwargs,
    )
    model = Captioner(encoder=torch.nn.Identity(), decoder=decoder).to(device)
    load_checkpoint(str(ckpt_path), model, device=str(device))
    return model.eval()


def feature_getter(dataset) -> Callable[[str], torch.Tensor]:
    """Hàm lấy đặc trưng [49, D] (float32) theo image_id từ EvalDataset (dataset.image_ids, dataset[idx])."""
    index = {image_id: k for k, image_id in enumerate(dataset.image_ids)}
    return lambda image_id: dataset[index[image_id]][0]


def sample_image_ids(image_ids: Sequence[str], n: int, seed: int = 42) -> List[str]:
    ids = sorted(image_ids)
    return random.Random(seed).sample(ids, min(n, len(ids)))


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
    """
    Sinh caption bằng beam search và trả về DANH SÁCH TOKEN ID (không gồm <start>/<end>).
    Mặc định trùng generate_captions_for_loader, nên câu sinh ra giống câu đã chấm điểm.
    """
    from src.inference import beam_search

    model = model.to(device).eval()
    memory = model.encode(_prepare_feature(feature, device))
    return beam_search(model, memory, vocab, beam_size=beam_size, max_len=max_len, length_penalty=length_penalty)


def ids_to_words(ids: Sequence[int], vocab) -> List[str]:
    """Token id -> từ hiển thị (bỏ '_' của từ ghép)."""
    return [vocab.itos.get(int(i), "<unk>").replace("_", " ") for i in ids]


def _caption_tensor(ids: Sequence[int], vocab, device: str) -> torch.Tensor:
    seq = [vocab.stoi["<start>"]] + [int(i) for i in ids] + [vocab.stoi["<end>"]]
    return torch.tensor([seq], dtype=torch.long, device=device)


@torch.no_grad()
def lstm_attention_maps(model, feature: torch.Tensor, ids: Sequence[int], vocab, device: str = "cuda") -> torch.Tensor:
    """
    Trọng số attention của LSTM_Attention cho từng từ của câu `ids` (teacher forcing trên chính câu đó).

    Ở chế độ eval, dropout tắt nên alpha giống hệt lúc giải mã. Căn chỉnh: decoder nhận [<start>, w1..wn]
    nên alphas[t] là attention dùng để dự đoán từ thứ t+1 (alphas[n] ứng với <end>, bị bỏ).
    Trả về tensor [n, 49].
    """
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
    """
    Cross-attention của TransformerCaptionDecoder theo từng layer và từng head cho câu `ids`.

    nn.TransformerDecoderLayer gọi multihead_attn với need_weights=False nên mặc định không có trọng số. Hàm này tạm bọc
    forward của multihead_attn ở mỗi layer để ép need_weights=True, average_attn_weights=False, rồi gỡ bỏ (kể cả khi lỗi).
    Không sửa file decoder.

    Căn chỉnh như lstm_attention_maps: hàng t ứng với từ thứ t+1 được dự đoán; hàng cuối (<end>) bị bỏ.
    Trả về tensor [num_layers, num_heads, n, 49].
    """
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
    stacked = torch.stack([store[i][0] for i in range(len(layers))], dim=0)  # [L, H, T, S]
    return stacked[:, :, :n, :]



def attention_entropy(alpha: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Entropy chuẩn hóa theo chiều cuối: 0 = tập trung một ô, 1 = đều tất cả các ô."""
    p = alpha.clamp_min(eps)
    return -(p * p.log()).sum(dim=-1) / math.log(alpha.size(-1))


def center_mass(mean_map: torch.Tensor, k: int = 3) -> float:
    """Tỉ lệ khối lượng attention nằm ở k×k ô giữa (lưới 7×7: phân bố đều cho 9/49 = 18.4%)."""
    h, w = mean_map.shape
    r0, c0 = (h - k) // 2, (w - k) // 2
    return float(mean_map[r0:r0 + k, c0:c0 + k].sum() / mean_map.sum())


def collect_attention_stats(
    model,
    kind: str,
    get_feature: Callable[[str], torch.Tensor],
    image_ids: Sequence[str],
    vocab,
    device: str = "cuda",
    beam_size: int = 5,
    grid: Tuple[int, int] = (7, 7),
) -> Dict[str, Any]:
    """
    Thống kê attention tổng hợp trên các ảnh (caption sinh bằng beam search).

    kind: "lstm" hoặc "transformer". Với LSTM, L = H = 1.
    Trả về dict:
        mean_map [L, gh, gw]: attention trung bình theo (layer) trên mọi từ và ảnh (đã chuẩn hóa tổng = 1),
        entropy  [L, H]     : entropy chuẩn hóa trung bình theo từng layer/head,
        peak     [L]        : giá trị đỉnh trung bình của bản đồ (đã trung bình các head),
        n_images, n_steps.
    """
    if kind not in ("lstm", "transformer"):
        raise ValueError("kind phải là 'lstm' hoặc 'transformer'")

    sum_map = ent_sum = peak_sum = None
    steps = used = 0
    for image_id in image_ids:
        feat = get_feature(image_id)
        ids = generate_ids(model, feat, vocab, beam_size=beam_size, device=device)
        if not ids:
            continue
        if kind == "lstm":
            a = lstm_attention_maps(model, feat, ids, vocab, device)[None, None]
        else:
            a = transformer_cross_attention(model, feat, ids, vocab, device)
        a = a.float()                                   # [L, H, n, S]
        avg = a.mean(dim=1)                             # [L, n, S]
        cur_map = avg.sum(dim=1)                        # [L, S]
        cur_ent = attention_entropy(a).sum(dim=2)       # [L, H]
        cur_peak = avg.max(dim=-1).values.sum(dim=1)    # [L]
        if sum_map is None:
            sum_map, ent_sum, peak_sum = cur_map, cur_ent, cur_peak
        else:
            sum_map, ent_sum, peak_sum = sum_map + cur_map, ent_sum + cur_ent, peak_sum + cur_peak
        steps += a.size(2)
        used += 1

    if used == 0:
        raise ValueError("Không có ảnh nào sinh được caption để thống kê.")
    mean_map = (sum_map / sum_map.sum(dim=-1, keepdim=True)).reshape(-1, grid[0], grid[1])
    return {"mean_map": mean_map, "entropy": ent_sum / steps, "peak": peak_sum / steps,
            "n_images": used, "n_steps": steps}


def load_image(
    file_name: str,
    search_dirs: Sequence[Any],
    coco_url: Optional[str] = None,
    cache_dir: Optional[Any] = None,
):
    """
    Mở ảnh theo tên file trong các thư mục tìm kiếm; nếu không có và có coco_url thì tải về cache_dir.
    Trả PIL.Image (RGB) hoặc None nếu không lấy được.
    """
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
    """
    Biến ảnh gốc thành ĐÚNG khung nhìn mà mô hình đã thấy, để bản đồ attention 7×7 chồng khớp ảnh:
        "cnn" (ResNet): resize thẳng (size, size), có bóp méo tỉ lệ như extract_features.py;
        "clip": resize cạnh ngắn = size rồi center crop.
    """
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
    max_words: int = 6,
    stopwords: Optional[set] = None,
) -> List[int]:
    """
    Chọn vị trí các TỪ NỘI DUNG để vẽ (bỏ từ chức năng như "một", "đang", "và" vì bản đồ của chúng thường tản mạn).
    Nếu nhiều hơn max_words thì lấy đều theo thứ tự câu.
    """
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


def plot_attention_rows(
    image,
    words: Sequence[str],
    positions: Sequence[int],
    rows: Sequence[Tuple[str, torch.Tensor]],
    backbone: str = "cnn",
    title: str = "",
    grid: Tuple[int, int] = (7, 7),
    size: int = 224,
    save_path: Optional[Any] = None,
    show: bool = True,
    cmap: str = "jet",
    overlay_alpha: float = 0.5,
):
    """
    Vẽ lưới attention: mỗi HÀNG là một nguồn (mô hình / layer / head) với tensor maps [n, S];
    cột đầu là ảnh, các cột sau là các từ ở `positions`.
    Mỗi bản đồ được chia cho giá trị đỉnh của chính nó để dễ nhìn, nên số "max=" dưới mỗi ô cho biết độ tập trung thật
    (bản đồ gần đều có max thấp, ví dụ ~0.02-0.05 với 49 ô). Số này nằm trong ô ảnh.
    """
    import matplotlib.pyplot as plt

    view = np.asarray(view_for_model(image, backbone, size))
    n_rows, n_cols = len(rows), 1 + len(positions)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2.3 * n_cols, 2.4 * n_rows + 0.9), squeeze=False)
    for r, (row_name, maps) in enumerate(rows):
        ax = axes[r][0]
        ax.imshow(view)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_ylabel(row_name, fontsize=8)
        if r == 0:
            ax.set_title("ảnh", fontsize=9)
        for c, p in enumerate(positions, start=1):
            ax = axes[r][c]
            amap = maps[p]
            heat = _upsample_map(amap, grid, size)
            ax.imshow(view)
            ax.imshow(heat / max(float(heat.max()), 1e-12), cmap=cmap, alpha=overlay_alpha, vmin=0, vmax=1)
            ax.axis("off")
            if r == 0:
                ax.set_title(words[p], fontsize=9)
            ax.text(0.5, 0.03, f"max={float(amap.max()):.2f}", transform=ax.transAxes, ha="center", va="bottom",
                    fontsize=7, color="white", bbox={"facecolor": "black", "alpha": 0.55, "pad": 1.5, "linewidth": 0})
    if title:
        fig.suptitle(title, fontsize=9, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93 if title else 1))
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return fig


def plot_image_grid(
    items: Sequence[Mapping[str, Any]],
    ncols: int = 5,
    save_path: Optional[Any] = None,
    show: bool = True,
    title: str = "",
):
    """Lưới ảnh nhỏ kèm chú thích. Mỗi item: {"image": PIL hoặc None, "title": str}. Ảnh None hiển thị ô trống."""
    import textwrap
    import matplotlib.pyplot as plt

    n = len(items)
    nrows = max(1, math.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 3.8 * nrows), squeeze=False)
    for k in range(nrows * ncols):
        ax = axes[k // ncols][k % ncols]
        ax.axis("off")
        if k >= n:
            continue
        if items[k].get("image") is not None:
            ax.imshow(items[k]["image"])
        ax.set_title(textwrap.fill(str(items[k].get("title", "")), 42), fontsize=6, loc="left")
    if title:
        fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=130, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return fig


def plot_mean_maps(
    maps: Mapping[str, torch.Tensor],
    save_path: Optional[Any] = None,
    show: bool = True,
):
    """Vẽ các bản đồ attention trung bình [gh, gw] cạnh nhau, tiêu đề kèm % khối lượng ở 3×3 ô giữa."""
    import matplotlib.pyplot as plt

    n = len(maps)
    fig, axes = plt.subplots(1, n, figsize=(3.0 * n, 3.2), squeeze=False)
    for ax, (name, m) in zip(axes[0], maps.items()):
        im = ax.imshow(m.numpy(), cmap="viridis")
        ax.set_title(f"{name}\ngiữa 3x3: {center_mass(m) * 100:.1f}%", fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return fig


def plot_head_entropy(
    entropy_lh: torch.Tensor,
    title: str = "",
    save_path: Optional[Any] = None,
    show: bool = True,
):
    """Heatmap entropy chuẩn hóa theo [layer, head] (0 = tập trung, 1 = đều)."""
    import matplotlib.pyplot as plt

    e = entropy_lh.numpy()
    fig, ax = plt.subplots(figsize=(1.0 * e.shape[1] + 2, 0.8 * e.shape[0] + 1.5))
    im = ax.imshow(e, cmap="magma", vmin=0, vmax=1)
    ax.set_xticks(range(e.shape[1]))
    ax.set_xticklabels([f"h{i}" for i in range(e.shape[1])], fontsize=8)
    ax.set_yticks(range(e.shape[0]))
    ax.set_yticklabels([f"L{i + 1}" for i in range(e.shape[0])], fontsize=8)
    for i in range(e.shape[0]):
        for j in range(e.shape[1]):
            ax.text(j, i, f"{e[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if e[i, j] < 0.6 else "black")
    ax.set_title(title, fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return fig