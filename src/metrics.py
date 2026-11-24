from typing import List, Dict

# Thống nhất thư viện đánh giá tiêu chuẩn: Sử dụng pycocoevalcap để đảm bảo tính nhất quán
# Định dạng dữ liệu thống nhất cho toàn bộ module metrics:
#   - gts (Ground Truths): Dict[str, List[str]] ánh xạ image_id (str) -> danh sách các câu tham chiếu [ref1, ref2, ..., ref5]
#   - res (Predictions):   Dict[str, List[str]] ánh xạ image_id (str) -> danh sách câu dự đoán [hyp]

def compute_bleu(
    gts: Dict[str, List[str]],
    res: Dict[str, List[str]]
) -> Dict[str, float]:
    """
    Tính toán điểm số BLEU-1, BLEU-2, BLEU-3, BLEU-4 dựa trên pycocoevalcap.bleu.
    
    Input:
        gts (Dict[str, List[str]]): Dict ánh xạ image_id (str) -> list các câu mô tả chuẩn.
        res (Dict[str, List[str]]): Dict ánh xạ image_id (str) -> list chứa 1 câu dự đoán từ mô hình.
    Output:
        Dict[str, float]: Từ điển kết quả {"BLEU-1": score, "BLEU-2": score, "BLEU-3": score, "BLEU-4": score}.
    """
    raise NotImplementedError("Chưa cài đặt hàm compute_bleu.")

def compute_cider(
    gts: Dict[str, List[str]],
    res: Dict[str, List[str]]
) -> float:
    """
    Tính toán chỉ số CIDEr (Consensus-based Image Description Evaluation) dựa trên pycocoevalcap.cider.
    Đây là metric chính dùng để chọn mô hình tốt nhất (Best Checkpoint) trong quá trình huấn luyện.
    
    Input:
        gts (Dict[str, List[str]]): Dict ánh xạ image_id -> list các câu mô tả chuẩn.
        res (Dict[str, List[str]]): Dict ánh xạ image_id -> list chứa câu dự đoán.
    Output:
        float: Điểm số CIDEr trung bình trên toàn bộ tập đánh giá.
    """
    raise NotImplementedError("Chưa cài đặt hàm compute_cider.")

def compute_rouge_l(
    gts: Dict[str, List[str]],
    res: Dict[str, List[str]]
) -> float:
    """
    Tính toán độ đo ROUGE-L (Longest Common Subsequence) dựa trên pycocoevalcap.rouge.
    
    Input:
        gts (Dict[str, List[str]]): Dict ánh xạ image_id -> list các câu mô tả chuẩn.
        res (Dict[str, List[str]]): Dict ánh xạ image_id -> list chứa câu dự đoán.
    Output:
        float: Điểm số ROUGE-L trung bình.
    """
    raise NotImplementedError("Chưa cài đặt hàm compute_rouge_l.")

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
        Dict[str, float]: Bảng kết quả tổng hợp {"BLEU-1": ..., "BLEU-2": ..., "BLEU-3": ..., "BLEU-4": ..., "CIDEr": ..., "ROUGE-L": ...}.
    """
    raise NotImplementedError("Chưa cài đặt hàm evaluate_all_metrics.")
