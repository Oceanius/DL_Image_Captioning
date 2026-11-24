from typing import Optional, List, Dict, Any, Tuple
import torch
import torch.nn as nn

class PositionalEncoding(nn.Module):
    """Sinusoidal Positional Encoding cung cấp thứ tự từ cho Transformer."""

    def __init__(
        self,
        d_model: int = 512,
        max_len: int = 200,
        dropout: float = 0.2
    ) -> None:
        """
        Khởi tạo ma trận vị trí cố định sin/cos.
        
        Input:
            d_model (int): Chiều vector biểu diễn ẩn.
            max_len (int): Chiều dài tối đa hỗ trợ.
            dropout (float): Tỷ lệ dropout.
        Output: None
        """
        super().__init__()
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Cộng vector vị trí vào embedding.
        
        Input:
            x (torch.Tensor): [Batch, Seq_Len, D_Model].
        Output:
            torch.Tensor: [Batch, Seq_Len, D_Model].
        """
        raise NotImplementedError

class TransformerCaptionDecoder(nn.Module):
    """Transformer Decoder tuân thủ giao thức 4 hàm thống nhất.
    
    Tự chiếu đặc trưng ảnh 2048 → d_model bên trong.
    Tự tạo causal mask và pad mask bên trong forward/step (nhận pad_idx ở constructor).
    train.py không cần biết gì về masking.
    
    Giá trị mặc định cho UIT-ViIC (~2700 ảnh): 3 lớp, ff=1024, dropout=0.2.
    Đây là điểm khởi đầu, nhóm cần tinh chỉnh trên tập val sao cho
    số tham số decoder xấp xỉ với LSTMAttentionDecoder.
    """

    def __init__(
        self,
        vocab_size: int,
        pad_idx: int = 0,
        encoder_dim: int = 2048,
        d_model: int = 512,
        nhead: int = 8,
        num_layers: int = 3,
        dim_feedforward: int = 1024,
        dropout: float = 0.2
    ) -> None:
        """
        Khởi tạo lớp chiếu memory, Embedding, PositionalEncoding, TransformerDecoderLayers, Linear fc out.
        
        Input:
            vocab_size (int): Kích thước từ vựng.
            pad_idx (int): ID token <pad> (dùng để tạo pad mask tự động, mặc định=0).
            encoder_dim (int): Chiều đặc trưng ảnh (2048).
            d_model (int): Chiều biểu diễn ẩn Transformer.
            nhead (int): Số attention heads.
            num_layers (int): Số khối Decoder (mặc định 3 cho UIT-ViIC).
            dim_feedforward (int): Chiều FFN (mặc định 1024 cho UIT-ViIC).
            dropout (float): Tỷ lệ dropout (mặc định 0.2 cho UIT-ViIC).
        Output: None
        """
        super().__init__()
        raise NotImplementedError

    def _generate_causal_mask(self, sz: int, device: torch.device) -> torch.Tensor:
        """
        Tạo causal mask tam giác trên [sz, sz] chặn nhìn trước từ tương lai.
        Đây là hàm nội bộ, KHÔNG cần gọi từ bên ngoài.
        
        Input:
            sz (int): Chiều dài chuỗi mục tiêu.
            device (torch.device): Thiết bị tạo tensor.
        Output:
            torch.Tensor: [sz, sz] với -inf tại vị trí tương lai.
        """
        raise NotImplementedError

    def _generate_pad_mask(self, captions: torch.Tensor) -> torch.Tensor:
        """
        Tạo pad mask dựa trên self.pad_idx. Đây là hàm nội bộ.
        
        Input:
            captions (torch.Tensor): [Batch, Seq_Len].
        Output:
            torch.Tensor: [Batch, Seq_Len] bool mask (True tại vị trí <pad>).
        """
        raise NotImplementedError

    def init_state(self, memory: torch.Tensor) -> Dict[str, Any]:
        """
        [1/4] Chiếu memory [B, 49, 2048] → [B, 49, d_model]. Khởi tạo bộ đệm token rỗng.
        
        Input:
            memory (torch.Tensor): [Batch, 49, 2048].
        Output:
            Dict[str, Any]: {"projected_memory": [B, 49, d_model], "generated_tokens": None}.
        """
        raise NotImplementedError

    def forward(
        self,
        memory: torch.Tensor,
        captions: torch.Tensor,
        lengths: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, None]:
        """
        [2/4] Lan truyền tiến toàn chuỗi. Tự tạo causal mask và pad mask bên trong.
        Chữ ký (memory, captions, lengths) đồng nhất với LSTM.
        
        Input:
            memory (torch.Tensor): [Batch, 49, 2048].
            captions (torch.Tensor): [Batch, Seq_Len].
            lengths (torch.Tensor, optional): [Batch] chiều dài thực (Transformer bỏ qua, chỉ nhận để khớp chữ ký).
        Output:
            Tuple[torch.Tensor, None]:
                - logits: [Batch, Seq_Len - 1, Vocab_Size].
                - None (Transformer không có alpha, trả None để đồng bộ với LSTM).
        """
        raise NotImplementedError

    def step(
        self,
        input_tokens: torch.Tensor,
        state: Dict[str, Any],
        memory: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """
        [3/4] Ghép token mới vào bộ đệm, forward lấy logits thô của vị trí cuối.
        
        Input:
            input_tokens (torch.Tensor): [Batch] token ID hiện tại.
            state (Dict[str, Any]): {"projected_memory", "generated_tokens"}.
            memory (torch.Tensor): [Batch, 49, 2048] (chỉ dùng nếu init_state chưa chiếu).
        Output:
            Tuple[torch.Tensor, Dict[str, Any]]:
                - logits: [Batch, Vocab_Size].
                - next_state: bộ đệm đã thêm token mới.
        """
        raise NotImplementedError

    def reorder_state(
        self,
        state: Dict[str, Any],
        new_indices: torch.Tensor
    ) -> Dict[str, Any]:
        """
        [4/4] Tái sắp xếp projected_memory và generated_tokens theo beam indices.
        
        Lưu ý bẫy cài đặt quan trọng:
            - init_state trả về {"projected_memory": tensor, "generated_tokens": None}.
            - Ở bước beam đầu tiên, state["generated_tokens"] có thể đang là None.
            - BẮT BUỘC kiểm tra: chỉ gọi .index_select(0, new_indices) khi giá trị tensor khác None,
              tránh lỗi AttributeError trên None ở bước đầu của beam search.
        
        Input:
            state (Dict[str, Any]): Trạng thái hiện tại {"projected_memory": tensor, "generated_tokens": Optional[tensor]}.
            new_indices (torch.Tensor): [Beam_Size] chỉ số các nhánh beam giữ lại.
        Output:
            Dict[str, Any]: Trạng thái sau khi index_select.
        """
        raise NotImplementedError("Chưa cài đặt hàm reorder_state của TransformerCaptionDecoder.")
