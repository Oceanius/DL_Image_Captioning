import sys
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

try:
    from src.models.captioner import Captioner
except ImportError:
    try:
        from models.captioner import Captioner
    except ImportError:
        Captioner = nn.Module  # Fallback để chạy được trước khi Người 2 tạo file captioner.py

try:
    from src.vocab import Vocabulary
except ImportError:
    from vocab import Vocabulary

try:
    from src.metrics import evaluate_all_metrics
except ImportError:
    evaluate_all_metrics = None


def greedy_search(
    model: nn.Module,
    memory: torch.Tensor,
    vocab: Vocabulary,
    max_len: int = 25
) -> List[int]:
    """
    Thuật toán tìm kiếm tham lam (Greedy Search) dùng chung cho cả LSTM và Transformer Decoder.
    Trả về danh sách token ID nội dung (đã loại bỏ <start> và <end>).
    """
    if max_len <= 0:
        return []

    device = memory.device
    start_idx = vocab.stoi["<start>"]
    end_idx = vocab.stoi["<end>"]
    pad_idx = vocab.stoi["<pad>"]

    state = model.decoder.init_state(memory)
    current_token = torch.tensor([start_idx], dtype=torch.long, device=device)
    generated_ids: List[int] = []

    with torch.no_grad():
        for _ in range(max_len):
            step_logits, state = model.decoder.step(current_token, state, memory)
            log_probs = F.log_softmax(step_logits, dim=-1)  # [1, Vocab_Size]
            log_probs[:, pad_idx] = -1e9  # Tránh sinh ra token <pad>

            next_token_id = int(torch.argmax(log_probs, dim=-1).item())
            if next_token_id == end_idx:
                break

            generated_ids.append(next_token_id)
            current_token = torch.tensor([next_token_id], dtype=torch.long, device=device)

    return generated_ids


def beam_search(
    model: nn.Module,
    memory: torch.Tensor,
    vocab: Vocabulary,
    beam_size: int = 5,
    max_len: int = 25,
    length_penalty: float = 0.7
) -> List[int]:
    """
    Thuật toán tìm kiếm chùm (Beam Search) dùng chung cho mọi Decoder thông qua giao thức 4 hàm.
    Áp dụng Length Penalty: score = cumulative_log_prob / ((5 + current_len) / 6.0) ** length_penalty.
    """
    if max_len <= 0:
        return []

    device = memory.device
    vocab_size = len(vocab)
    k = min(beam_size, vocab_size)

    start_idx = vocab.stoi["<start>"]
    end_idx = vocab.stoi["<end>"]
    pad_idx = vocab.stoi["<pad>"]

    completed_hyps: List[Tuple[List[int], float]] = []

    with torch.no_grad():
        # Bước 0: chạy từ <start> với batch_size = 1
        state = model.decoder.init_state(memory)
        start_token = torch.tensor([start_idx], dtype=torch.long, device=device)
        step_logits, state = model.decoder.step(start_token, state, memory)  # [1, V]

        log_probs = F.log_softmax(step_logits, dim=-1).squeeze(0)  # [V]
        log_probs[pad_idx] = -1e9
        log_probs[start_idx] = -1e9

        top_scores, top_words = torch.topk(log_probs, k=k, dim=-1)

        # Nhân bản state sang k nhánh beam thông qua reorder_state
        init_indices = torch.zeros(k, dtype=torch.long, device=device)
        state = model.decoder.reorder_state(state, init_indices)
        memory_k = memory.expand(k, -1, -1).contiguous()

        active_seqs: List[List[int]] = []
        active_scores: List[float] = []
        active_words: List[int] = []
        keep_indices: List[int] = []

        for idx in range(k):
            w = int(top_words[idx].item())
            sc = float(top_scores[idx].item())
            if w == end_idx:
                completed_hyps.append(([], sc))
            else:
                active_seqs.append([w])
                active_scores.append(sc)
                active_words.append(w)
                keep_indices.append(idx)

        if len(keep_indices) < k and len(keep_indices) > 0:
            keep_tensor = torch.tensor(keep_indices, dtype=torch.long, device=device)
            state = model.decoder.reorder_state(state, keep_tensor)
            memory_k = memory_k[: len(keep_indices)]

        # Các bước tiếp theo từ 1 đến max_len - 1
        for _ in range(1, max_len):
            k_curr = len(active_seqs)
            if k_curr == 0:
                break

            inp_tokens = torch.tensor(active_words, dtype=torch.long, device=device)  # [k_curr]
            step_logits, state = model.decoder.step(inp_tokens, state, memory_k)     # [k_curr, V]

            log_probs = F.log_softmax(step_logits, dim=-1)
            log_probs[:, pad_idx] = -1e9
            log_probs[:, start_idx] = -1e9

            prev_scores = torch.tensor(active_scores, dtype=log_probs.dtype, device=device).unsqueeze(1)
            total_scores = prev_scores + log_probs  # [k_curr, V]

            top_scores, top_flat_indices = torch.topk(total_scores.view(-1), k=k_curr, dim=0)
            prev_beam_indices = top_flat_indices // vocab_size
            next_word_indices = top_flat_indices % vocab_size

            # Reorder state theo các nhánh beam được giữ lại
            state = model.decoder.reorder_state(state, prev_beam_indices)

            next_seqs: List[List[int]] = []
            next_scores: List[float] = []
            next_words: List[int] = []
            survivor_indices: List[int] = []

            for idx in range(k_curr):
                b_idx = int(prev_beam_indices[idx].item())
                w_id = int(next_word_indices[idx].item())
                sc = float(top_scores[idx].item())
                seq = active_seqs[b_idx]

                if w_id == end_idx:
                    completed_hyps.append((seq, sc))
                else:
                    next_seqs.append(seq + [w_id])
                    next_scores.append(sc)
                    next_words.append(w_id)
                    survivor_indices.append(idx)

            if len(survivor_indices) == 0:
                active_seqs = []
                break

            if len(survivor_indices) < k_curr:
                keep_tensor = torch.tensor(survivor_indices, dtype=torch.long, device=device)
                state = model.decoder.reorder_state(state, keep_tensor)
                memory_k = memory_k[: len(survivor_indices)]

            active_seqs = next_seqs
            active_scores = next_scores
            active_words = next_words

        # Nếu chưa có giả thuyết nào chạm <end>, lấy các nhánh đang chạy tốt nhất
        if len(completed_hyps) == 0:
            for seq, sc in zip(active_seqs, active_scores):
                completed_hyps.append((seq, sc))

    # Chọn giả thuyết có điểm phạt độ dài cao nhất
    best_seq: List[int] = []
    best_final_score = float("-inf")

    for seq, cum_log_prob in completed_hyps:
        current_len = max(1, len(seq))
        lp = ((5.0 + current_len) / 6.0) ** length_penalty
        final_score = cum_log_prob / lp
        if final_score > best_final_score:
            best_final_score = final_score
            best_seq = seq

    return best_seq


def generate_caption(
    model: nn.Module,
    image_or_feature: torch.Tensor,
    vocab: Vocabulary,
    method: str = "beam",
    beam_size: int = 5,
    max_len: int = 25,
    length_penalty: float = 0.7,
    device: str = "cuda"
) -> str:
    """
    Sinh câu chú thích tiếng Việt hoàn chỉnh cho một ảnh đơn lẻ (ảnh thô [1, 3, H, W] hoặc feature [1, 49, 2048]).
    """
    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    model = model.to(dev).eval()

    # Chuẩn hóa chiều batch:
    # - [49, 2048] (dim=2) -> [1, 49, 2048]
    # - [3, H, W]  (dim=3, không phải [1, 49, 2048]) -> [1, 3, H, W]
    if image_or_feature.dim() == 2:
        image_or_feature = image_or_feature.unsqueeze(0)
    elif image_or_feature.dim() == 3 and image_or_feature.shape[1:] != (49, 2048):
        image_or_feature = image_or_feature.unsqueeze(0)

    # Đảm bảo float32 nếu feature được load từ file .pt float16
    image_or_feature = image_or_feature.to(dev).float()

    with torch.no_grad():
        memory = model.encode(image_or_feature)  # [1, 49, 2048]

        if method == "greedy":
            token_ids = greedy_search(model, memory, vocab, max_len=max_len)
        elif method == "beam":
            token_ids = beam_search(
                model,
                memory,
                vocab,
                beam_size=beam_size,
                max_len=max_len,
                length_penalty=length_penalty
            )
        else:
            raise ValueError(f"Phương pháp giải mã không hợp lệ: '{method}'. Chọn 'greedy' hoặc 'beam'.")

    return vocab.decode(token_ids, skip_special_tokens=True)


def _unpack_eval_batch(batch: Tuple[Any, Any, Any]):
    """Hỗ trợ cả 2 thứ tự trả về của eval loader: (data, refs, ids) và (data, ids, refs)."""
    batch_data, item1, item2 = batch
    if len(item1) > 0 and isinstance(item1[0], (list, tuple)):
        return batch_data, item2, item1
    return batch_data, item1, item2


def generate_captions_for_loader(
    model: nn.Module,
    loader: DataLoader,
    vocab: Vocabulary,
    method: str = "beam",
    beam_size: int = 5,
    max_len: int = 25,
    length_penalty: float = 0.7,
    device: str = "cuda"
) -> Dict[str, List[str]]:
    """
    Sinh chú thích hàng loạt cho toàn bộ evaluation DataLoader.
    Trả về từ điển res chuẩn COCO: {str(image_id): [predicted_caption]}.
    """
    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    model = model.to(dev).eval()

    results: Dict[str, List[str]] = {}

    with torch.no_grad():
        for batch in loader:
            batch_data, batch_image_ids, _ = _unpack_eval_batch(batch)
            batch_data = batch_data.to(dev).float()
            batch_memory = model.encode(batch_data)  # [B, 49, 2048]

            for i in range(batch_memory.size(0)):
                single_memory = batch_memory[i : i + 1]  # [1, 49, 2048]
                if method == "greedy":
                    token_ids = greedy_search(model, single_memory, vocab, max_len=max_len)
                elif method == "beam":
                    token_ids = beam_search(
                        model,
                        single_memory,
                        vocab,
                        beam_size=beam_size,
                        max_len=max_len,
                        length_penalty=length_penalty
                    )
                else:
                    raise ValueError(f"Phương pháp giải mã không hợp lệ: '{method}'.")

                caption_str = vocab.decode(token_ids, skip_special_tokens=True)
                img_id = batch_image_ids[i].item() if torch.is_tensor(batch_image_ids[i]) else batch_image_ids[i]
                results[str(img_id)] = [caption_str]

    return results


def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    vocab: Vocabulary,
    method: str = "beam",
    beam_size: int = 5,
    max_len: int = 25,
    length_penalty: float = 0.7,
    device: str = "cuda"
) -> Dict[str, float]:
    """
    Đánh giá toàn diện mô hình trên tập Val/Test bằng BLEU-1..4, CIDEr, ROUGE-L.
    """
    if evaluate_all_metrics is None:
        raise ImportError(
            "Chưa tìm thấy hàm evaluate_all_metrics trong src/metrics.py (phần việc của Người 3)."
        )

    res = generate_captions_for_loader(
        model=model,
        loader=loader,
        vocab=vocab,
        method=method,
        beam_size=beam_size,
        max_len=max_len,
        length_penalty=length_penalty,
        device=device
    )

    gts: Dict[str, List[str]] = {}
    for batch in loader:
        _, batch_image_ids, batch_references = _unpack_eval_batch(batch)
        for img_id, refs in zip(batch_image_ids, batch_references):
            key = str(img_id.item() if torch.is_tensor(img_id) else img_id)
            gts[key] = list(refs)

    return evaluate_all_metrics(gts, res)


# ==============================================================================
# KIỂM THỬ ĐẦU VÀO / ĐẦU RA (I/O) CHO CẢ 2 MÔ HÌNH (LSTM & TRANSFORMER)
# ==============================================================================

if __name__ == "__main__":
    DATA_DIR = _PROJECT_ROOT / "data"

    vocab = Vocabulary.load(DATA_DIR / "vocab.json")
    features = torch.load(DATA_DIR / "features_resnet50.pt", map_location="cpu")

    sample_id = next(iter(features))
    sample_feat = features[sample_id].unsqueeze(0)  # [1, 49, 2048] float16

    class _MockLSTMDecoder(nn.Module):
        def __init__(self, vocab_size: int):
            super().__init__()
            self.proj = nn.Linear(2048, vocab_size)

        def init_state(self, memory: torch.Tensor) -> Dict[str, Any]:
            b = memory.size(0)
            return {
                "hidden": torch.zeros(b, 512, device=memory.device),
                "cell": torch.zeros(b, 512, device=memory.device),
                "alpha": None  # Kiểm tra bẫy None ở bước đầu beam search
            }

        def step(self, input_tokens: torch.Tensor, state: Dict[str, Any], memory: torch.Tensor):
            b = input_tokens.size(0)
            logits = self.proj(memory.mean(dim=1))
            next_state = {
                "hidden": state["hidden"] + 0.1,
                "cell": state["cell"],
                "alpha": torch.full((b, 49), 1.0 / 49.0, device=memory.device)
            }
            return logits, next_state

        def reorder_state(self, state: Dict[str, Any], new_indices: torch.Tensor) -> Dict[str, Any]:
            return {
                k: (v.index_select(0, new_indices) if v is not None else None)
                for k, v in state.items()
            }

    class _MockTransformerDecoder(nn.Module):
        def __init__(self, vocab_size: int):
            super().__init__()
            self.proj = nn.Linear(2048, vocab_size)

        def init_state(self, memory: torch.Tensor) -> Dict[str, Any]:
            return {
                "projected_memory": memory[..., :512],
                "generated_tokens": None  # Kiểm tra bẫy None ở bước đầu beam search
            }

        def step(self, input_tokens: torch.Tensor, state: Dict[str, Any], memory: torch.Tensor):
            logits = self.proj(memory.mean(dim=1))
            tok = input_tokens.unsqueeze(1)
            gen = tok if state["generated_tokens"] is None else torch.cat([state["generated_tokens"], tok], dim=1)
            return logits, {"projected_memory": state["projected_memory"], "generated_tokens": gen}

        def reorder_state(self, state: Dict[str, Any], new_indices: torch.Tensor) -> Dict[str, Any]:
            return {
                k: (v.index_select(0, new_indices) if v is not None else None)
                for k, v in state.items()
            }

    class _MockCaptioner(nn.Module):
        def __init__(self, decoder: nn.Module):
            super().__init__()
            self.encoder = nn.Identity()
            self.decoder = decoder

        def encode(self, x: torch.Tensor) -> torch.Tensor:
            assert x.dim() == 3 and x.shape[1:] == (49, 2048), f"Sai shape feature: {x.shape}"
            return self.encoder(x)

    for model_name, dec in [
        ("CNN-LSTM Attention", _MockLSTMDecoder(len(vocab))),
        ("CNN-Transformer Decoder", _MockTransformerDecoder(len(vocab)))
    ]:
        mock_model = _MockCaptioner(dec)
        cap_greedy = generate_caption(mock_model, sample_feat, vocab, method="greedy", max_len=10, device="cpu")
        cap_beam = generate_caption(mock_model, sample_feat, vocab, method="beam", beam_size=3, max_len=10, device="cpu")
        print(f"[{model_name}] Greedy: '{cap_greedy}' | Beam: '{cap_beam}'")

    print("\nKIỂM THỬ I/O INFERENCE CHO CẢ 2 MÔ HÌNH THÀNH CÔNG!")