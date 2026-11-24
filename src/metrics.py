from typing import List, Dict, Tuple

# Thống nhất cách đánh giá: cài đặt thuần Python (chỉ dùng thư viện typing như bản gốc),
# bám đúng công thức và hằng số của pycocoevalcap (BLEU corpus-level, CIDEr-D, ROUGE-L)
# để kết quả nhất quán với các bài báo dùng bộ công cụ COCO Caption.
# Định dạng dữ liệu thống nhất cho toàn bộ module metrics:
#   - gts (Ground Truths): Dict[str, List[str]] ánh xạ image_id (str) -> danh sách các câu tham chiếu [ref1, ref2, ..., ref5]
#   - res (Predictions):   Dict[str, List[str]] ánh xạ image_id (str) -> danh sách câu dự đoán [hyp]
#
# Quy ước chung của module:
#   - Câu tiếng Việt đã được tách từ ghép ở bước offline (nối bằng '_', ví dụ 'học_sinh'),
#     nên chỉ cần chuẩn hóa nhẹ: viết thường và gộp khoảng trắng, sau đó tách token theo khoảng trắng.
#   - Điểm trả về theo thang 100 (pycocoevalcap gốc trả thang 0 - 1), khớp với quy ước
#     min_delta = 0.1 của EarlyStopping. Muốn dùng thang 0 - 1 chỉ cần đổi SCORE_SCALE = 1.0.

SCORE_SCALE = 100.0

# Hằng số toán học (không import math): số Euler e và ln(2)
_E = 2.718281828459045
_LN2 = 0.6931471805599453

def _ln(x: float) -> float:
    """
    Logarit tự nhiên của số dương x, tính thuần Python (thay cho math.log).
    Đây là hàm nội bộ, chỉ dùng cho CIDEr (idf = ln(số ảnh) - ln(document frequency)).
    
    Cách tính: đưa x về đoạn [0.5, 2) bằng cách nhân/chia 2 (cộng/trừ k * ln2),
    sau đó dùng chuỗi ln(m) = 2 * (z + z^3/3 + z^5/5 + ...) với z = (m - 1) / (m + 1), |z| <= 1/3
    nên 30 số hạng đã cho độ chính xác ~1e-16.
    
    Input:
        x (float): Số dương.
    Output:
        float: ln(x).
    """
    if x <= 0:
        raise ValueError("_ln chỉ nhận số dương.")
    k = 0
    while x >= 2.0:
        x /= 2.0
        k += 1
    while x < 0.5:
        x *= 2.0
        k -= 1
    z = (x - 1.0) / (x + 1.0)
    z_squared = z * z
    term = z
    total = 0.0
    for i in range(1, 60, 2):
        total += term / i
        term *= z_squared
    return k * _LN2 + 2.0 * total

def _prepare(
    gts: Dict[str, List[str]],
    res: Dict[str, List[str]]
) -> Tuple[Dict[str, List[str]], Dict[str, List[str]]]:
    """
    Kiểm tra tính hợp lệ và chuẩn hóa gts/res trước khi tính điểm.
    Đây là hàm nội bộ, được mọi hàm compute_* gọi lại (chạy nhiều lần vẫn cho cùng kết quả).
    
    Kiểm tra:
        - gts và res không rỗng, có cùng tập image_id.
        - Mỗi ảnh trong res có đúng 1 câu dự đoán, mỗi ảnh trong gts có ít nhất 1 câu tham chiếu.
    Chuẩn hóa:
        - Viết thường, strip và gộp mọi khoảng trắng liên tiếp thành 1 dấu cách.
    
    Input:
        gts (Dict[str, List[str]]): image_id -> list câu tham chiếu.
        res (Dict[str, List[str]]): image_id -> list chứa 1 câu dự đoán.
    Output:
        Tuple[Dict, Dict]: (gts, res) đã chuẩn hóa, cùng thứ tự image_id như gts.
    """
    if not gts or not res:
        raise ValueError("gts và res không được rỗng.")

    gts_ids = set(gts.keys())
    res_ids = set(res.keys())
    if gts_ids != res_ids:
        only_gts = sorted(gts_ids - res_ids)[:5]
        only_res = sorted(res_ids - gts_ids)[:5]
        raise ValueError(
            f"gts và res phải có cùng tập image_id. "
            f"Chỉ có trong gts: {len(gts_ids - res_ids)} (ví dụ {only_gts}); "
            f"chỉ có trong res: {len(res_ids - gts_ids)} (ví dụ {only_res})."
        )

    def normalize(sentence: str) -> str:
        return " ".join(sentence.lower().split())

    clean_gts: Dict[str, List[str]] = {}
    clean_res: Dict[str, List[str]] = {}
    for image_id in gts:
        refs = gts[image_id]
        hyps = res[image_id]
        if len(refs) < 1:
            raise ValueError(f"Ảnh {image_id} không có câu tham chiếu nào trong gts.")
        if len(hyps) != 1:
            raise ValueError(
                f"Ảnh {image_id} phải có đúng 1 câu dự đoán trong res, nhận được {len(hyps)}."
            )
        clean_gts[image_id] = [normalize(ref) for ref in refs]
        clean_res[image_id] = [normalize(hyps[0])]

    return clean_gts, clean_res

def _count_ngrams(tokens: List[str], max_n: int = 4) -> Dict[Tuple[str, ...], int]:
    """
    Đếm số lần xuất hiện của mọi n-gram (n = 1..max_n) trong một câu.
    Đây là hàm nội bộ dùng chung cho BLEU và CIDEr.
    
    Input:
        tokens (List[str]): Danh sách token của câu.
        max_n (int): n-gram lớn nhất (mặc định 4).
    Output:
        Dict[Tuple[str, ...], int]: n-gram (dạng tuple) -> số lần xuất hiện.
    """
    counts: Dict[Tuple[str, ...], int] = {}
    for n in range(1, max_n + 1):
        for i in range(len(tokens) - n + 1):
            ngram = tuple(tokens[i:i + n])
            counts[ngram] = counts.get(ngram, 0) + 1
    return counts

def compute_bleu(
    gts: Dict[str, List[str]],
    res: Dict[str, List[str]]
) -> Dict[str, float]:
    """
    Tính toán điểm số BLEU-1, BLEU-2, BLEU-3, BLEU-4 theo công thức của pycocoevalcap.bleu.
    
    Chi tiết:
        - BLEU cấp corpus: cộng dồn số n-gram đúng (đã clip theo số lần xuất hiện tối đa trong các câu tham chiếu)
          và số n-gram sinh ra trên toàn tập, rồi mới tính độ chính xác; không phải trung bình BLEU từng câu.
        - BLEU-k là trung bình nhân của độ chính xác n-gram từ 1 đến k (trọng số đều nhau).
        - Phạt độ dài (brevity penalty) exp(1 - 1/ratio) khi tổng độ dài câu dự đoán ngắn hơn tổng độ dài
          tham chiếu, với độ dài tham chiếu của mỗi ảnh là câu có độ dài gần nhất câu dự đoán (hòa thì lấy câu ngắn hơn).
        - Hằng số làm mượt rất nhỏ (tiny = 1e-15, small = 1e-9) giống pycocoevalcap để tránh chia cho 0.
    
    Input:
        gts (Dict[str, List[str]]): Dict ánh xạ image_id (str) -> list các câu mô tả chuẩn.
        res (Dict[str, List[str]]): Dict ánh xạ image_id (str) -> list chứa 1 câu dự đoán từ mô hình.
    Output:
        Dict[str, float]: Từ điển kết quả {"BLEU-1": score, "BLEU-2": score, "BLEU-3": score, "BLEU-4": score} (thang 100).
    """
    gts, res = _prepare(gts, res)

    max_n = 4
    small = 1e-9
    tiny = 1e-15

    total_test_len = 0
    total_ref_len = 0
    guess = [0] * max_n    # số n-gram mô hình sinh ra, theo từng n
    correct = [0] * max_n  # số n-gram đúng (đã clip), theo từng n

    for image_id in gts:
        hyp_tokens = res[image_id][0].split()
        ref_tokens_list = [ref.split() for ref in gts[image_id]]
        test_len = len(hyp_tokens)

        # Với mỗi n-gram, số lần xuất hiện nhiều nhất trong một câu tham chiếu (dùng để clip)
        max_ref_counts: Dict[Tuple[str, ...], int] = {}
        for ref_tokens in ref_tokens_list:
            for ngram, count in _count_ngrams(ref_tokens, max_n).items():
                if count > max_ref_counts.get(ngram, 0):
                    max_ref_counts[ngram] = count

        # Độ dài tham chiếu "gần nhất" với độ dài câu dự đoán (hòa thì lấy độ dài nhỏ hơn)
        ref_len = min((abs(len(ref_tokens) - test_len), len(ref_tokens)) for ref_tokens in ref_tokens_list)[1]

        total_test_len += test_len
        total_ref_len += ref_len
        for n in range(1, max_n + 1):
            guess[n - 1] += max(0, test_len - n + 1)
        for ngram, count in _count_ngrams(hyp_tokens, max_n).items():
            correct[len(ngram) - 1] += min(max_ref_counts.get(ngram, 0), count)

    ratio = (total_test_len + tiny) / (total_ref_len + small)

    results: Dict[str, float] = {}
    cumulative_precision = 1.0
    for k in range(max_n):
        cumulative_precision *= (correct[k] + tiny) / (guess[k] + small)
        bleu_k = cumulative_precision ** (1.0 / (k + 1))
        if ratio < 1:
            bleu_k *= _E ** (1 - 1 / ratio)
        results[f"BLEU-{k + 1}"] = bleu_k * SCORE_SCALE
    return results

def compute_cider(
    gts: Dict[str, List[str]],
    res: Dict[str, List[str]]
) -> float:
    """
    Tính toán chỉ số CIDEr (Consensus-based Image Description Evaluation) theo công thức của pycocoevalcap.cider.
    Đây là metric chính dùng để chọn mô hình tốt nhất (Best Checkpoint) trong quá trình huấn luyện.
    
    Chi tiết (bản CIDEr-D, n-gram 1..4, sigma = 6.0):
        - Mỗi câu được biểu diễn bằng vector TF-IDF theo từng n-gram, trong đó
          idf = ln(số ảnh) - ln(số ảnh có chứa n-gram đó trong tập tham chiếu).
          Vì vậy điểm CIDEr phụ thuộc vào tập đánh giá: chỉ so sánh các mô hình trên cùng một tập (cùng gts).
        - Độ tương đồng cosine giữa câu dự đoán và từng câu tham chiếu được clip (min) theo tần suất,
          nhân phạt độ dài dạng Gauss exp(-(chênh lệch độ dài)^2 / (2 * sigma^2)).
        - Điểm mỗi ảnh = trung bình theo n của tổng tương đồng trên các tham chiếu, chia số tham chiếu, nhân 10.
    
    Input:
        gts (Dict[str, List[str]]): Dict ánh xạ image_id -> list các câu mô tả chuẩn.
        res (Dict[str, List[str]]): Dict ánh xạ image_id -> list chứa câu dự đoán.
    Output:
        float: Điểm số CIDEr trung bình trên toàn bộ tập đánh giá (thang 100).
    """
    gts, res = _prepare(gts, res)

    max_n = 4
    sigma = 6.0

    hyp_counts_list: List[Dict[Tuple[str, ...], int]] = []
    refs_counts_list: List[List[Dict[Tuple[str, ...], int]]] = []
    document_frequency: Dict[Tuple[str, ...], int] = {}

    for image_id in gts:
        hyp_counts_list.append(_count_ngrams(res[image_id][0].split(), max_n))
        refs_counts = [_count_ngrams(ref.split(), max_n) for ref in gts[image_id]]
        refs_counts_list.append(refs_counts)

        # Document frequency: mỗi n-gram chỉ được đếm 1 lần cho mỗi ảnh (dù xuất hiện ở nhiều tham chiếu)
        ngrams_of_image = set()
        for ref_counts in refs_counts:
            ngrams_of_image.update(ref_counts.keys())
        for ngram in ngrams_of_image:
            document_frequency[ngram] = document_frequency.get(ngram, 0) + 1

    log_num_images = _ln(float(len(refs_counts_list)))

    def counts_to_vector(counts: Dict[Tuple[str, ...], int]):
        """Đổi bộ đếm n-gram thành (vector TF-IDF theo từng n, norm theo từng n, độ dài)."""
        vector: List[Dict[Tuple[str, ...], float]] = [{} for _ in range(max_n)]
        norm = [0.0] * max_n
        length = 0
        for ngram, term_freq in counts.items():
            # n-gram không có trong tập tham chiếu được tính df = 1 (ln 1 = 0)
            log_df = _ln(max(1.0, float(document_frequency.get(ngram, 0))))
            index = len(ngram) - 1
            weight = float(term_freq) * (log_num_images - log_df)
            vector[index][ngram] = weight
            norm[index] += weight ** 2
            # Giống pycocoevalcap: độ dài được tính từ số bigram (chênh lệch giữa 2 câu vẫn bằng chênh lệch số từ)
            if index == 1:
                length += term_freq
        norm = [value ** 0.5 for value in norm]
        return vector, norm, length

    def similarity(vec_hyp, vec_ref, norm_hyp, norm_ref, length_hyp, length_ref) -> List[float]:
        """Cosine similarity có clip và phạt độ dài Gauss, trả về list độ tương đồng theo từng n."""
        delta = float(length_hyp - length_ref)
        length_penalty = _E ** (-(delta ** 2) / (2 * sigma ** 2))
        values = [0.0] * max_n
        for n in range(max_n):
            for ngram, weight_hyp in vec_hyp[n].items():
                weight_ref = vec_ref[n].get(ngram, 0.0)
                values[n] += min(weight_hyp, weight_ref) * weight_ref
            if norm_hyp[n] != 0 and norm_ref[n] != 0:
                values[n] /= (norm_hyp[n] * norm_ref[n])
            values[n] *= length_penalty
        return values

    image_scores: List[float] = []
    for hyp_counts, refs_counts in zip(hyp_counts_list, refs_counts_list):
        vec_hyp, norm_hyp, length_hyp = counts_to_vector(hyp_counts)
        summed = [0.0] * max_n
        for ref_counts in refs_counts:
            vec_ref, norm_ref, length_ref = counts_to_vector(ref_counts)
            values = similarity(vec_hyp, vec_ref, norm_hyp, norm_ref, length_hyp, length_ref)
            for n in range(max_n):
                summed[n] += values[n]
        score = (sum(summed) / max_n) / len(refs_counts) * 10.0
        image_scores.append(score)

    return sum(image_scores) / len(image_scores) * SCORE_SCALE

def _lcs_length(first: List[str], second: List[str]) -> int:
    """
    Độ dài chuỗi con chung dài nhất (Longest Common Subsequence) của hai danh sách token.
    Đây là hàm nội bộ cho ROUGE-L, quy hoạch động với 2 dòng nên tốn O(len(second)) bộ nhớ.
    
    Input:
        first (List[str]): Danh sách token thứ nhất.
        second (List[str]): Danh sách token thứ hai.
    Output:
        int: Độ dài LCS.
    """
    previous = [0] * (len(second) + 1)
    for token_a in first:
        current = [0] * (len(second) + 1)
        for j, token_b in enumerate(second, start=1):
            if token_a == token_b:
                current[j] = previous[j - 1] + 1
            else:
                current[j] = max(previous[j], current[j - 1])
        previous = current
    return previous[len(second)]

def compute_rouge_l(
    gts: Dict[str, List[str]],
    res: Dict[str, List[str]]
) -> float:
    """
    Tính toán độ đo ROUGE-L (Longest Common Subsequence) theo công thức của pycocoevalcap.rouge.
    
    Chi tiết:
        - Với mỗi ảnh: tính precision và recall dựa trên LCS với từng câu tham chiếu, lấy precision lớn nhất
          và recall lớn nhất (riêng biệt) trên các tham chiếu, rồi tính F-measure với beta = 1.2.
        - Điểm cuối là trung bình trên các ảnh.
    
    Input:
        gts (Dict[str, List[str]]): Dict ánh xạ image_id -> list các câu mô tả chuẩn.
        res (Dict[str, List[str]]): Dict ánh xạ image_id -> list chứa câu dự đoán.
    Output:
        float: Điểm số ROUGE-L trung bình (thang 100).
    """
    gts, res = _prepare(gts, res)

    beta = 1.2
    image_scores: List[float] = []
    for image_id in gts:
        candidate = res[image_id][0].split()
        if not candidate:
            image_scores.append(0.0)
            continue

        precision_max = 0.0
        recall_max = 0.0
        for ref in gts[image_id]:
            reference = ref.split()
            lcs = _lcs_length(reference, candidate)
            precision_max = max(precision_max, lcs / float(len(candidate)))
            if reference:
                recall_max = max(recall_max, lcs / float(len(reference)))

        if precision_max != 0 and recall_max != 0:
            score = ((1 + beta ** 2) * precision_max * recall_max) / float(recall_max + beta ** 2 * precision_max)
        else:
            score = 0.0
        image_scores.append(score)

    return sum(image_scores) / len(image_scores) * SCORE_SCALE

def evaluate_all_metrics(
    gts: Dict[str, List[str]],
    res: Dict[str, List[str]]
) -> Dict[str, float]:
    """
    Hàm tổng hợp duy nhất nhận vào định dạng chuẩn gts và res, tính toán toàn bộ các metric (BLEU-1..4, CIDEr, ROUGE-L)
    để lập bảng so sánh hiệu năng giữa mô hình CNN-LSTM Attention và Transformer Decoder.
    
    Input:
        gts (Dict[str, List[str]]): Từ điển nhãn chuẩn (image_id -> [refs]).
        res (Dict[str, List[str]]): Từ điển kết quả sinh ra (image_id -> [hyp]).
    Output:
        Dict[str, float]: Bảng kết quả tổng hợp {"BLEU-1": ..., "BLEU-2": ..., "BLEU-3": ..., "BLEU-4": ..., "CIDEr": ..., "ROUGE-L": ...}
        (thang 100).
    """
    # Kiểm tra và chuẩn hóa một lần; các hàm compute_* chuẩn hóa lại không làm thay đổi kết quả
    gts, res = _prepare(gts, res)

    results: Dict[str, float] = {}
    results.update(compute_bleu(gts, res))
    results["CIDEr"] = compute_cider(gts, res)
    results["ROUGE-L"] = compute_rouge_l(gts, res)
    return results
