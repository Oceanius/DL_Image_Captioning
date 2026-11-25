import json
from pathlib import Path
from collections import Counter

from pyvi import ViTokenizer


CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent if CURRENT_DIR.name == "src" else CURRENT_DIR
DATA_DIR = PROJECT_ROOT / "data"


class Vocabulary:

    def __init__(self, freq_threshold: int = 2):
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

    def __len__(self) -> int:
        return len(self.itos)

    def tokenize(self, text: str, pretokenized: bool = True):
        text = str(text).lower().strip()
        if pretokenized:
            return text.split()
        return ViTokenizer.tokenize(text).split()

    def build_vocabulary(self, sentence_list, pretokenized: bool = True):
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

    def numericalize(self, text: str, add_special_tokens: bool = False, pretokenized: bool = True):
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

    def encode(self, text: str, add_special_tokens: bool = False, pretokenized: bool = True):
        return self.numericalize(
            text,
            add_special_tokens=add_special_tokens,
            pretokenized=pretokenized
        )

    def decode(self, ids, skip_special_tokens: bool = True) -> str:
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

    # Lưu Vocabulary sang định dạng JSON
    def save(self, path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        payload = {
            "freq_threshold": self.freq_threshold,
            "stoi": self.stoi,
            "itos": {str(k): v for k, v in self.itos.items()}
        }

        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

        print(f"Đã lưu Vocabulary (JSON) tại: {path}")

    # Tải Vocabulary từ định dạng JSON
    @classmethod
    def load(cls, path) -> "Vocabulary":
        path = Path(path)
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)

        if not isinstance(payload, dict) or "stoi" not in payload or "itos" not in payload:
            raise ValueError(f"File JSON không chứa dữ liệu Vocabulary hợp lệ: {path}")

        vocab = cls(freq_threshold=payload.get("freq_threshold", 2))
        vocab.stoi = {str(k): int(v) for k, v in payload["stoi"].items()}
        vocab.itos = {int(k): str(v) for k, v in payload["itos"].items()}
        return vocab

    from_json = load
    to_json = save

def main():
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

    vocab_path = DATA_DIR / "vocab.json"
    vocab.save(vocab_path)

    sample_caption = captions[0]
    encoded = vocab.encode(sample_caption, add_special_tokens=True, pretokenized=True)
    decoded = vocab.decode(encoded)

    print("\n========== KIỂM TRA ==========")
    print("Caption gốc:", sample_caption)
    print("Tokenized:", vocab.tokenize(sample_caption, pretokenized=True))
    print("Encoded:", encoded)
    print("Decoded:", decoded)

    loaded_vocab = Vocabulary.load(vocab_path)
    assert len(loaded_vocab) == len(vocab)
    assert loaded_vocab.stoi == vocab.stoi
    assert loaded_vocab.itos == vocab.itos

    print("\nKIỂM TRA LƯU/TẢI JSON THÀNH CÔNG!")


if __name__ == "__main__":
    main()