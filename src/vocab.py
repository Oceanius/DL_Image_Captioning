import json
import pickle
from pathlib import Path
from collections import Counter

from pyvi import ViTokenizer


# Tự động xác định thư mục gốc dự án (dù file nằm ở root hay trong src/)
CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent if CURRENT_DIR.name == "src" else CURRENT_DIR
DATA_DIR = PROJECT_ROOT / "data"


class Vocabulary:

    def __init__(self, freq_threshold=2):
        self.itos = {
            0: "<pad>",
            1: "<start>",
            2: "<end>",
            3: "<unk>"
        }
        self.stoi = {
            "<pad>": 0,
            "<start>": 1,
            "<end>": 2,
            "<unk>": 3
        }
        self.freq_threshold = freq_threshold

    def __len__(self):
        return len(self.itos)

    # 1. Tách từ tiếng Việt
    # pretokenized=True: dùng cho dữ liệu đã qua clean_annotations.py (đã nối từ ghép bằng '_')
    # pretokenized=False: dùng cho câu thô nhập lúc inference
    def tokenize(self, text, pretokenized=True):
        text = str(text).lower().strip()
        if pretokenized:
            return text.split()
        return ViTokenizer.tokenize(text).split()

    # 2. Xây dựng Vocabulary
    def build_vocabulary(self, sentence_list, pretokenized=True):
        frequencies = Counter()

        for sentence in sentence_list:
            frequencies.update(self.tokenize(sentence, pretokenized=pretokenized))

        valid_words = [
            word for word, count in frequencies.items()
            if count >= self.freq_threshold
        ]
        valid_words.sort(key=lambda word: (-frequencies[word], word))

        for word in valid_words:
            idx = len(self.itos)
            self.stoi[word] = idx
            self.itos[idx] = word

    # 3. Chuyển câu thành dãy ID
    def numericalize(self, text, add_special_tokens=False, pretokenized=True):
        tokens = self.tokenize(text, pretokenized=pretokenized)

        numericalized = [
            self.stoi.get(token, self.stoi["<unk>"])
            for token in tokens
        ]

        if add_special_tokens:
            numericalized = (
                [self.stoi["<start>"]]
                + numericalized
                + [self.stoi["<end>"]]
            )

        return numericalized

    # Alias hỗ trợ cách gọi encode
    def encode(self, text, add_special_tokens=False, pretokenized=True):
        return self.numericalize(
            text,
            add_special_tokens=add_special_tokens,
            pretokenized=pretokenized
        )

    # 4. Chuyển dãy ID thành câu hoàn chỉnh
    def decode(self, ids, skip_special_tokens=True):
        tokens = []
        special_tokens = {"<pad>", "<start>", "<end>", "<unk>"}

        for idx in ids:
            idx = int(idx)
            word = self.itos.get(idx, "<unk>")

            if word == "<end>":
                if not skip_special_tokens:
                    tokens.append(word)
                break

            if skip_special_tokens and word in special_tokens:
                continue

            tokens.append(word)

        return " ".join(tokens).replace(" _", "_").replace("_", " ")

    # 5. Lưu Vocabulary
    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with open(path, "wb") as f:
            pickle.dump(self, f)

        print(f"Đã lưu Vocabulary tại: {path}")

    # 6. Tải Vocabulary
    @classmethod
    def load(cls, path):
        with open(path, "rb") as f:
            vocab = pickle.load(f)

        if not isinstance(vocab, cls):
            raise TypeError("File không chứa đối tượng Vocabulary hợp lệ!")

        return vocab


# 7. Đọc dữ liệu và xây dựng Vocabulary
def main():
    # Ưu tiên train_clean.json (từ clean_annotations.py), fallback sang train_data.json
    json_path = DATA_DIR / "train_clean.json"
    if not json_path.exists():
        json_path = DATA_DIR / "train_data.json"

    print(f"Đang đọc dữ liệu từ: {json_path}")

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, dict) or "annotations" not in data:
        raise ValueError("Cấu trúc file JSON không hợp lệ!")

    annotations = data["annotations"]

    captions = [
        ann["caption"]
        for ann in annotations
        if isinstance(ann, dict)
        and isinstance(ann.get("caption"), str)
        and ann["caption"].strip()
    ]

    print(f"Số lượng annotations: {len(annotations)}")
    print(f"Số caption hợp lệ: {len(captions)}")

    vocab = Vocabulary(freq_threshold=2)
    print("\nĐang xây dựng Vocabulary...")
    vocab.build_vocabulary(captions, pretokenized=True)
    print(f"Kích thước Vocabulary: {len(vocab)}")

    vocab_path = DATA_DIR / "vocab.pkl"
    vocab.save(vocab_path)

    # Kiểm tra encode và decode
    sample_caption = captions[0]
    encoded = vocab.encode(sample_caption, add_special_tokens=True, pretokenized=True)
    decoded = vocab.decode(encoded)

    print("\n========== KIỂM TRA ==========")
    print("Caption gốc:", sample_caption)
    print("Tokenized:", vocab.tokenize(sample_caption, pretokenized=True))
    print("Encoded:", encoded)
    print("Decoded:", decoded)

    print("\nCác token đặc biệt:")
    for token in ["<pad>", "<start>", "<end>", "<unk>"]:
        print(f"{token}: {vocab.stoi[token]}")

    loaded_vocab = Vocabulary.load(vocab_path)
    assert len(loaded_vocab) == len(vocab)
    assert loaded_vocab.stoi == vocab.stoi
    assert loaded_vocab.itos == vocab.itos

    print("\nKIỂM TRA LƯU/TẢI THÀNH CÔNG!")
    print("HOÀN TẤT XÂY DỰNG VOCABULARY!")


if __name__ == "__main__":
    main()