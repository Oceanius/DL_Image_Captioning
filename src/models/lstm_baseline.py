from typing import Tuple, Dict, Any, Optional
import torch
import torch.nn as nn


class LSTM_Baseline(nn.Module):
    """
    Baseline CNN + LSTM không có Attention (Show and Tell style).
    Sử dụng trung bình toàn cục của feature map [B, 49, encoder_dim] -> [B, encoder_dim]
    để khởi tạo trạng thái ẩn (h_0, c_0) cho LSTMCell, tuân thủ giao thức 4 hàm chung.
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 256,
        encoder_dim: int = 2048,
        decoder_dim: int = 512,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
        self.encoder_dim = encoder_dim
        self.decoder_dim = decoder_dim
        self.embed_dim = embed_dim
        self.vocab_size = vocab_size

        self.dropout = nn.Dropout(dropout)
        self.embedding = nn.Embedding(vocab_size, embed_dim)

        self.init_h = nn.Linear(encoder_dim, decoder_dim)
        self.init_c = nn.Linear(encoder_dim, decoder_dim)
        self.lstm = nn.LSTMCell(embed_dim, decoder_dim)
        self.fc = nn.Linear(decoder_dim, vocab_size)

    def init_state(self, memory: torch.Tensor) -> Dict[str, Any]:
        mean_memory = memory.mean(dim=1)
        h_0 = torch.tanh(self.init_h(mean_memory))
        c_0 = torch.tanh(self.init_c(mean_memory))
        return {"h": h_0, "c": c_0}

    def step(
        self,
        input_tokens: torch.Tensor,
        hidden_state: Dict[str, Any],
        memory: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        embedding = self.dropout(self.embedding(input_tokens))
        h = hidden_state["h"]
        c = hidden_state["c"]

        h_new, c_new = self.lstm(embedding, (h, c))
        logits = self.fc(self.dropout(h_new))

        return logits, {"h": h_new, "c": c_new}

    def forward(
        self,
        memory: torch.Tensor,
        captions: torch.Tensor,
        lengths: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        _, max_seq_len = captions.size()
        hidden_state = self.init_state(memory)

        logits_list = []
        for t in range(max_seq_len - 1):
            input_tokens = captions[:, t]
            step_logits, hidden_state = self.step(input_tokens, hidden_state, memory)
            logits_list.append(step_logits.unsqueeze(1))

        logits = torch.cat(logits_list, dim=1)
        return logits, None

    def reorder_state(
        self,
        hidden_state: Dict[str, Any],
        indices: torch.Tensor,
    ) -> Dict[str, Any]:
        return {
            key: (value.index_select(0, indices) if value is not None else None)
            for key, value in hidden_state.items()
        }
