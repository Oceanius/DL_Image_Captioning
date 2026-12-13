import os
import sys
from pathlib import Path
import argparse
import pandas as pd
import torch

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.vocab import Vocabulary
from src.dataset import get_eval_dataloader
from src.utils import load_checkpoint
from src.inference import evaluate_model
from src.models.captioner import Captioner
from src.models.lstm_attention import LSTM_Attention
from src.models.transformer_decoder import TransformerCaptionDecoder

def run_evaluation(
    cnn_lstm_ckpt: str,
    transformer_ckpt: str,
    test_json: str,
    vocab_path: str,
    features_path: str,
    beam_size: int = 5,
    device: str = "cuda",
    lstm_spatial: bool = False,
    transformer_spatial: bool = False
) -> pd.DataFrame:
    device = torch.device(device if torch.cuda.is_available() else "cpu")
    vocab = Vocabulary.from_json(vocab_path)
    
    test_loader = get_eval_dataloader(
        json_path=test_json,
        vocab=vocab,
        features_path=features_path,
        batch_size=64
    )
    
    decoder_lstm = LSTM_Attention(
        vocab_size=len(vocab),
        embed_dim=256,
        encoder_dim=2048,
        decoder_dim=512,
        attention_dim=256,
        use_spatial_encoding=lstm_spatial
    )
    model_lstm = Captioner(encoder=torch.nn.Identity(), decoder=decoder_lstm).to(device)
    load_checkpoint(cnn_lstm_ckpt, model_lstm, device=str(device))
    
    decoder_tf = TransformerCaptionDecoder(
        vocab_size=len(vocab),
        pad_idx=vocab.stoi["<pad>"],
        encoder_dim=2048,
        d_model=512,
        nhead=8,
        num_layers=3,
        dim_feedforward=1024,
        use_spatial_encoding=transformer_spatial
    )
    model_tf = Captioner(encoder=torch.nn.Identity(), decoder=decoder_tf).to(device)
    load_checkpoint(transformer_ckpt, model_tf, device=str(device))
    
    m_lstm = evaluate_model(model_lstm, test_loader, vocab, method="beam", beam_size=beam_size, device=str(device))
    m_tf = evaluate_model(model_tf, test_loader, vocab, method="beam", beam_size=beam_size, device=str(device))
    
    data = {
        "Mô hình": ["CNN + LSTM Attention", "Transformer Decoder"],
        "BLEU-1": [f"{m_lstm['BLEU-1']:.2f}", f"{m_tf['BLEU-1']:.2f}"],
        "BLEU-2": [f"{m_lstm['BLEU-2']:.2f}", f"{m_tf['BLEU-2']:.2f}"],
        "BLEU-3": [f"{m_lstm['BLEU-3']:.2f}", f"{m_tf['BLEU-3']:.2f}"],
        "BLEU-4": [f"{m_lstm['BLEU-4']:.2f}", f"{m_tf['BLEU-4']:.2f}"],
        "CIDEr":  [f"{m_lstm['CIDEr']:.2f}",  f"{m_tf['CIDEr']:.2f}"],
        "ROUGE-L":[f"{m_lstm['ROUGE-L']:.2f}",f"{m_tf['ROUGE-L']:.2f}"]
    }
    df = pd.DataFrame(data)
    return df

