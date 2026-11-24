from typing import Tuple, Dict, Any, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

class Attention(nn.Module):
    def __init__(self, encoder_dim: int = 2048, decoder_dim: int = 512, attention_dim: int = 256) -> None:
        super().__init__()
        self.encoder_att = nn.Linear(encoder_dim, attention_dim)
        self.decoder_att = nn.Linear(decoder_dim, attention_dim)
        self.full_att = nn.Linear(attention_dim, 1)


    # Hàm forward
    # Input: encoder_out (torch.Tensor): Tensor đặc trưng từ CNN với shape (batch_size, num_patches, encoder_dim)
    #        decoder_hidden (torch.Tensor): Tensor trạng thái ẩn từ LSTM với shape (batch_size, decoder_dim)
    # Output: context (torch.Tensor): Tensor ngữ cảnh với shape (batch_size, encoder_dim)
    #         alpha (torch.Tensor): Tensor trọng số chú ý với shape (batch_size, num_patches)
    def forward(self, encoder_out: torch.Tensor, decoder_hidden: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        att1 = self.encoder_att(encoder_out)
        att2 = self.decoder_att(decoder_hidden)
        score = self.full_att(torch.tanh(att1 + att2.unsqueeze(1))).squeeze(2)
        alpha = F.softmax(score, dim=1)
        context = (encoder_out * alpha.unsqueeze(2)).sum(dim=1)
        return context, alpha


class LSTM_Attention(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int = 256, encoder_dim: int = 2048, decoder_dim: int = 512, attention_dim: int = 256, dropout: float = 0.5) -> None:
        super().__init__()
        self.encoder_dim = encoder_dim
        self.decoder_dim = decoder_dim
        self.embed_dim = embed_dim
        self.vocab_size = vocab_size

        self.dropout = nn.Dropout(dropout)
        self.attention = Attention(encoder_dim, decoder_dim, attention_dim)
        self.embedding = nn.Embedding(vocab_size, embed_dim)

        self.init_h = nn.Linear(encoder_dim, decoder_dim)
        self.init_c = nn.Linear(encoder_dim, decoder_dim)
        self.lstm = nn.LSTMCell(embed_dim + encoder_dim, decoder_dim)
        self.fc = nn.Linear(decoder_dim, vocab_size)


    # Hàm khởi tạo trạng thái ẩn của LSTM dựa trên đặc trưng từ CNN
    # Input: memory (torch.Tensor): Tensor đặc trưng từ CNN với shape (batch_size, num_patches, encoder_dim)
    # Output: hidden_state (Dict[str, torch.Tensor]): Dictionary chứa trạng thái ẩn h và c với shape (batch_size, decoder_dim)
    def init_hidden_state(self, memory: torch.Tensor) -> Dict[str, Any]:
        mean_memory = memory.mean(dim=1)
        h_0 = torch.tanh(self.init_h(mean_memory))
        c_0 = torch.tanh(self.init_c(mean_memory))
        return {"h": h_0, "c": c_0}


    # Hàm thực hiện một bước dự đoán từ LSTM có attention
    # Input: input_tokens (torch.Tensor): Tensor token đầu vào với shape (batch_size,)
    #        hidden_state (Dict[str, torch.Tensor]): Dictionary chứa trạng thái ẩn h và c với shape (batch_size, decoder_dim)
    #        memory (torch.Tensor): Tensor đặc trưng từ CNN với shape (batch_size, num_patches, encoder_dim)
    # Output: logits (torch.Tensor): Tensor xác suất dự đoán với shape (batch_size, vocab_size)
    #         new_hidden_state (Dict[str, torch.Tensor]): Dictionary chứa trạng thái ẩn mới h và c với shape (batch_size, decoder_dim) và alpha (trọng số chú ý)
    def step(self, input_tokens: torch.Tensor, hidden_state: Dict[str, Any], memory: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, Any]]:
        embedding = self.embedding(input_tokens)
        h = hidden_state["h"]
        c = hidden_state["c"]

        context, alpha = self.attention(memory, h)
        lstm_input = torch.cat([embedding, context], dim=1)
        h_new, c_new = self.lstm(lstm_input, (h, c))
        logits = self.fc(self.dropout(h_new))

        new_hidden_state = {"h": h_new, "c": c_new, "alpha": alpha}
        return logits, new_hidden_state


    # Hàm forward cho toàn bộ chuỗi đầu vào
    # Input: memory (torch.Tensor): Tensor đặc trưng từ CNN với shape (batch_size, num_patches, encoder_dim)
    #        captions (torch.Tensor): Tensor câu chú thích với shape (batch_size, max_seq_len)
    #        lengths (Optional[torch.Tensor]): Tensor độ dài câu chú thích với shape (batch_size,)
    # Output: logits (torch.Tensor): Tensor xác suất dự đoán với shape (batch_size, max_seq_len - 1, vocab_size)
    #         alphas (torch.Tensor): Tensor trọng số chú ý với shape (batch_size, max_seq_len - 1, num_patches)
    def forward(self, memory: torch.Tensor, captions: torch.Tensor, lengths: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        batchsize, max_seq_len = captions.size()
        hidden_state = self.init_hidden_state(memory)

        logits_list = []
        alpha_list = []
        for t in range(max_seq_len - 1):
            input_tokens = captions[:, t]
            step_logits, hidden_state = self.step(input_tokens, hidden_state, memory)
            logits_list.append(step_logits.unsqueeze(1))
            alpha_list.append(hidden_state["alpha"].unsqueeze(1))

        logits = torch.cat(logits_list, dim=1)
        alphas = torch.cat(alpha_list, dim=1)
        return logits, alphas


    # Hàm sắp xếp lại trạng thái ẩn của LSTM theo chỉ số mới
    # Input: hidden_state (Dict[str, torch.Tensor]): Dictionary chứa trạng thái ẩn h và c với shape (batch_size, decoder_dim)
    #        indices (torch.Tensor): Tensor chỉ số mới với shape (batch_size,)
    # Output: new_hidden_state (Dict[str, torch.Tensor]): Dictionary chứa trạng thái ẩn mới h và c với shape (batch_size, decoder_dim)
    def reorder_hidden_state(self, hidden_state: Dict[str, Any], indices: torch.Tensor) -> Dict[str, Any]:
        new_hidden_state = {}
        for key, value in hidden_state.items():
            if value is not None:
                new_hidden_state[key] = value.index_select(0, indices)
            else:
                new_hidden_state[key] = None
        return new_hidden_state