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
        
        Công thức (Vaswani et al., 2017):
            PE[pos, 2i]   = sin(pos / 10000^(2i / d_model))
            PE[pos, 2i+1] = cos(pos / 10000^(2i / d_model))
        Ma trận được đăng ký là buffer (không phải tham số học được) với persistent=False,
        nên không nằm trong state_dict và không làm lệch checkpoint nếu đổi max_len.
        
        Input:
            d_model (int): Chiều vector biểu diễn ẩn.
            max_len (int): Chiều dài tối đa hỗ trợ.
            dropout (float): Tỷ lệ dropout.
        Output: None
        """
        super().__init__()
        self.max_len = max_len
        self.dropout = nn.Dropout(p=dropout)

        # position: [max_len, 1], div_term: [ceil(d_model / 2)]
        position = torch.arange(max_len, dtype=torch.float).unsqueeze(1)
        div_term = 10000.0 ** (-torch.arange(0, d_model, 2, dtype=torch.float) / d_model)

        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        # Cột lẻ có floor(d_model / 2) cột: cắt div_term để vẫn đúng khi d_model lẻ
        pe[:, 1::2] = torch.cos(position * div_term[: d_model // 2])

        # [1, max_len, d_model] để broadcast theo batch (batch_first=True)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Cộng vector vị trí vào embedding.
        
        Input:
            x (torch.Tensor): [Batch, Seq_Len, D_Model].
        Output:
            torch.Tensor: [Batch, Seq_Len, D_Model].
        """
        seq_len = x.size(1)
        if seq_len > self.max_len:
            raise ValueError(
                f"Chiều dài chuỗi ({seq_len}) vượt quá max_len của PositionalEncoding ({self.max_len})."
            )
        x = x + self.pe[:, :seq_len].to(x.dtype)
        return self.dropout(x)


class SpatialPositionalEncoding2D(nn.Module):
    """2D Learnable Spatial Positional Encoding cho lưới đặc trưng ảnh [H, W] (mặc định 7x7 = 49)."""

    def __init__(self, d_model: int = 512, grid_size: Tuple[int, int] = (7, 7)) -> None:
        super().__init__()
        self.grid_h, self.grid_w = int(grid_size[0]), int(grid_size[1])
        d_row = d_model // 2
        d_col = d_model - d_row
        self.row_embed = nn.Embedding(self.grid_h, d_row)
        self.col_embed = nn.Embedding(self.grid_w, d_col)
        nn.init.normal_(self.row_embed.weight, mean=0.0, std=d_model ** -0.5)
        nn.init.normal_(self.col_embed.weight, mean=0.0, std=d_model ** -0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        expected_patches = self.grid_h * self.grid_w
        if x.size(1) != expected_patches:
            raise ValueError(
                f"SpatialPositionalEncoding2D kỳ vọng {expected_patches} patch "
                f"({self.grid_h}x{self.grid_w}), nhận được {x.size(1)}."
            )
        device = x.device
        rows = torch.arange(self.grid_h, device=device)
        cols = torch.arange(self.grid_w, device=device)
        r_emb = self.row_embed(rows).unsqueeze(1).expand(self.grid_h, self.grid_w, -1)
        c_emb = self.col_embed(cols).unsqueeze(0).expand(self.grid_h, self.grid_w, -1)
        pos = torch.cat([r_emb, c_emb], dim=-1).reshape(1, expected_patches, -1)
        return x + pos.to(dtype=x.dtype)

class TransformerCaptionDecoder(nn.Module):
    """Transformer Decoder tuân thủ giao thức 4 hàm thống nhất.
    
    Tự chiếu đặc trưng ảnh 2048 → d_model bên trong.
    Tự tạo causal mask và pad mask bên trong forward/step (nhận pad_idx ở constructor).
    train.py không cần biết gì về masking.
    
    Giá trị mặc định cho UIT-ViIC (~2700 ảnh): 3 lớp, ff=1024, dropout=0.2.
    Đây là điểm khởi đầu, nhóm cần tinh chỉnh trên tập val sao cho
    số tham số decoder xấp xỉ với LSTMAttentionDecoder.
    
    Luồng dữ liệu:
        memory [B, 49, 2048] --memory_proj--> [B, 49, d_model]  (key/value cho cross-attention)
        captions [B, T] --embedding * sqrt(d_model)--> + positional encoding
            --> N x (masked self-attention -> cross-attention -> FFN) --> fc_out --> logits [B, T, V]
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
        dropout: float = 0.2,
        use_spatial_pos: bool = False,
        spatial_grid: Tuple[int, int] = (7, 7),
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
        if d_model % nhead != 0:
            raise ValueError(f"d_model ({d_model}) phải chia hết cho nhead ({nhead}).")

        self.vocab_size = vocab_size
        self.pad_idx = pad_idx
        self.encoder_dim = encoder_dim
        self.d_model = d_model

        # Chiếu đặc trưng ảnh ResNet/CLIP -> d_model để làm memory cho cross-attention
        self.memory_proj = nn.Linear(encoder_dim, d_model)
        self.spatial_pos: Optional[SpatialPositionalEncoding2D] = (
            SpatialPositionalEncoding2D(d_model=d_model, grid_size=spatial_grid)
            if use_spatial_pos
            else None
        )

        # Embedding từ; padding_idx giữ vector <pad> bằng 0 và không nhận gradient
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        self.pos_encoding = PositionalEncoding(d_model=d_model, dropout=dropout)

        # batch_first=True: mọi tensor có dạng [Batch, Seq, Dim], khớp với phần còn lại của dự án
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)

        # Chiếu về không gian từ vựng, trả logits thô (không softmax)
        self.fc_out = nn.Linear(d_model, vocab_size)

        self._init_weights()

    def _init_weights(self) -> None:
        """
        Khởi tạo trọng số. Đây là hàm nội bộ, được gọi một lần ở cuối __init__.
            - Các ma trận trong khối decoder, memory_proj, fc_out: Xavier uniform, bias = 0.
            - Embedding: N(0, d_model^-0.5) (sau khi nhân sqrt(d_model) sẽ có phương sai ~1),
              riêng vector <pad> giữ bằng 0.
        
        Input: None
        Output: None
        """
        for param in self.decoder.parameters():
            if param.dim() > 1:
                nn.init.xavier_uniform_(param)

        nn.init.xavier_uniform_(self.memory_proj.weight)
        nn.init.zeros_(self.memory_proj.bias)
        nn.init.xavier_uniform_(self.fc_out.weight)
        nn.init.zeros_(self.fc_out.bias)

        nn.init.normal_(self.embedding.weight, mean=0.0, std=self.d_model ** -0.5)
        with torch.no_grad():
            self.embedding.weight[self.pad_idx].zero_()

    def _generate_causal_mask(self, sz: int, device: torch.device) -> torch.Tensor:
        """
        Tạo causal mask tam giác trên [sz, sz] chặn nhìn trước từ tương lai.
        Đây là hàm nội bộ, KHÔNG cần gọi từ bên ngoài.
        
        Ví dụ sz = 3:
            [[0, -inf, -inf],
             [0,    0, -inf],
             [0,    0,    0]]
        Vị trí i chỉ được attend tới các vị trí j <= i.
        
        Input:
            sz (int): Chiều dài chuỗi mục tiêu.
            device (torch.device): Thiết bị tạo tensor.
        Output:
            torch.Tensor: [sz, sz] với -inf tại vị trí tương lai.
        """
        return torch.triu(
            torch.full((sz, sz), float("-inf"), device=device),
            diagonal=1
        )

    def _generate_pad_mask(self, captions: torch.Tensor) -> torch.Tensor:
        """
        Tạo pad mask dựa trên self.pad_idx. Đây là hàm nội bộ.
        
        Input:
            captions (torch.Tensor): [Batch, Seq_Len].
        Output:
            torch.Tensor: [Batch, Seq_Len] bool mask (True tại vị trí <pad>).
        """
        return captions == self.pad_idx

    def _check_memory(self, memory: torch.Tensor) -> None:
        """
        Kiểm tra hình dạng memory đầu vào. Đây là hàm nội bộ.
        
        Input:
            memory (torch.Tensor): Kỳ vọng [Batch, 49, encoder_dim].
        Output: None (raise ValueError nếu sai số chiều).
        """
        if memory.dim() != 3 or memory.size(-1) != self.encoder_dim:
            raise ValueError(
                f"memory phải có dạng [Batch, 49, {self.encoder_dim}], nhận được {tuple(memory.shape)}."
            )

    def _decode(self, tokens: torch.Tensor, projected_memory: torch.Tensor) -> torch.Tensor:
        """
        Lõi tính toán dùng chung cho forward (huấn luyện) và step (sinh câu):
        embedding -> positional encoding -> N khối decoder (kèm causal mask + pad mask) -> fc_out.
        Đây là hàm nội bộ.
        
        Input:
            tokens (torch.Tensor): [Batch, T] token ID đầu vào của decoder.
            projected_memory (torch.Tensor): [Batch, 49, d_model] memory đã chiếu.
        Output:
            torch.Tensor: [Batch, T, Vocab_Size] logits thô cho mọi vị trí.
        """
        seq_len = tokens.size(1)

        # Causal mask (float, -inf) và pad mask (bool -> float) cùng kiểu để tránh cảnh báo
        # "mismatched key_padding_mask and attn_mask" của PyTorch.
        tgt_mask = self._generate_causal_mask(seq_len, tokens.device)
        pad_mask = self._generate_pad_mask(tokens)
        tgt_key_padding_mask = torch.zeros_like(pad_mask, dtype=torch.float32).masked_fill(
            pad_mask, float("-inf")
        )

        # Nhân sqrt(d_model) để cân bằng độ lớn embedding với positional encoding
        x = self.embedding(tokens) * self.d_model ** 0.5
        x = self.pos_encoding(x)

        out = self.decoder(
            tgt=x,
            memory=projected_memory,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_key_padding_mask
        )
        return self.fc_out(out)

    def _project_memory(self, memory: torch.Tensor) -> torch.Tensor:
        projected = self.memory_proj(memory)
        if self.spatial_pos is not None:
            projected = self.spatial_pos(projected)
        return projected

    def init_state(self, memory: torch.Tensor) -> Dict[str, Any]:
        """
        [1/4] Chiếu memory [B, 49, D] → [B, 49, d_model] (kèm 2D spatial pos nếu bật).
        """
        self._check_memory(memory)
        return {
            "projected_memory": self._project_memory(memory),
            "generated_tokens": None
        }

    def forward(
        self,
        memory: torch.Tensor,
        captions: torch.Tensor,
        lengths: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, None]:
        """
        [2/4] Lan truyền tiến toàn chuỗi. Tự tạo causal mask và pad mask bên trong.
        Chữ ký (memory, captions, lengths) đồng nhất với LSTM.
        
        Teacher forcing: đầu vào decoder là captions[:, :-1] (bắt đầu bằng <start>),
        logits tại vị trí t dự đoán token captions[:, t + 1]. Nhờ causal mask,
        toàn bộ T vị trí được tính song song trong một lần forward.
        
        Input:
            memory (torch.Tensor): [Batch, 49, 2048].
            captions (torch.Tensor): [Batch, Seq_Len].
            lengths (torch.Tensor, optional): [Batch] chiều dài thực (Transformer bỏ qua, chỉ nhận để khớp chữ ký).
        Output:
            Tuple[torch.Tensor, None]:
                - logits: [Batch, Seq_Len - 1, Vocab_Size].
                - None (Transformer không có alpha, trả None để đồng bộ với LSTM).
        """
        self._check_memory(memory)
        if captions.dim() != 2 or captions.size(1) < 2:
            raise ValueError(
                f"captions phải có dạng [Batch, Seq_Len] với Seq_Len >= 2, nhận được {tuple(captions.shape)}."
            )

        projected_memory = self._project_memory(memory)
        decoder_input = captions[:, :-1]
        logits = self._decode(decoder_input, projected_memory)
        return logits, None

    def step(
        self,
        input_tokens: torch.Tensor,
        state: Dict[str, Any],
        memory: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """
        [3/4] Ghép token mới vào bộ đệm, forward lấy logits thô của vị trí cuối.
        
        Không dùng KV-cache: mỗi bước chạy lại decoder trên toàn bộ chuỗi đã sinh.
        Với max_len = 25 chi phí này nhỏ và giúp state chỉ gồm 2 tensor, dễ reorder theo beam.
        
        Input:
            input_tokens (torch.Tensor): [Batch] token ID hiện tại.
            state (Dict[str, Any]): {"projected_memory", "generated_tokens"}.
            memory (torch.Tensor): [Batch, 49, 2048] (chỉ dùng nếu init_state chưa chiếu).
        Output:
            Tuple[torch.Tensor, Dict[str, Any]]:
                - logits: [Batch, Vocab_Size].
                - next_state: bộ đệm đã thêm token mới.
        """
        projected_memory = state.get("projected_memory")
        if projected_memory is None:
            self._check_memory(memory)
            projected_memory = self._project_memory(memory)

        # [Batch] -> [Batch, 1]
        new_token = input_tokens.reshape(-1, 1)
        previous_tokens = state.get("generated_tokens")
        if previous_tokens is None:
            generated_tokens = new_token
        else:
            generated_tokens = torch.cat([previous_tokens, new_token], dim=1)

        # Chỉ lấy logits của vị trí cuối cùng (token vừa nhập) -> [Batch, Vocab_Size]
        logits = self._decode(generated_tokens, projected_memory)[:, -1, :]

        next_state = {
            "projected_memory": projected_memory,
            "generated_tokens": generated_tokens
        }
        return logits, next_state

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
        new_state: Dict[str, Any] = {}
        for key, value in state.items():
            if isinstance(value, torch.Tensor):
                indices = new_indices.to(device=value.device, dtype=torch.long)
                new_state[key] = value.index_select(0, indices)
            else:
                # None (hoặc giá trị không phải tensor) được giữ nguyên
                new_state[key] = value
        return new_state
