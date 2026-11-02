import json
import pickle
from collections import Counter
from pyvi import ViTokenizer

class Vocabulary:
    def __init__(self, freq_threshold=2):
        self.itos = {0: "<pad>", 1: "<start>", 2: "<end>", 3: "<unk>"}
        self.stoi = {"<pad>": 0, "<start>": 1, "<end>": 2, "<unk>": 3}
        self.freq_threshold = freq_threshold

    def __len__(self):
        return len(self.itos)

    def tokenize(self, text):
        text = str(text).lower().strip()
        return ViTokenizer.tokenize(text).split()

    def build_vocabulary(self, sentence_list):
        frequencies = Counter()
        idx = 4

        for sentence in sentence_list:
            for word in self.tokenize(sentence):
                frequencies[word] += 1
                if frequencies[word] == self.freq_threshold:
                    self.stoi[word] = idx
                    self.itos[idx] = word
                    idx += 1

    def numericalize(self, text):
        tokenized_text = self.tokenize(text)
        return [
            self.stoi[token] if token in self.stoi else self.stoi["<unk>"]
            for token in tokenized_text
        ]

def main():
    print("Đang đọc file nhãn data/train_data.json...")
    with open("data/train_data.json", "r", encoding="utf-8") as f:
        data = json.load(f)

    captions = []
    # Đọc danh sách câu chú thích từ key 'annotations' hoặc 'images'
    if "annotations" in data:
        for ann in data["annotations"]:
            captions.append(ann["caption"])
    elif "images" in data:
        for img in data["images"]:
            if "captions" in img:
                captions.extend(img["captions"])
            elif "caption" in img:
                captions.append(img["caption"])
    elif isinstance(data, list):
        for item in data:
            if isinstance(item.get("caption"), list):
                captions.extend(item["caption"])
            else:
                captions.append(item["caption"])

    print(f"-> Thu thập được tổng cộng: {len(captions)} câu chú thích tiếng Việt.")

    # Xây dựng từ điển với các từ xuất hiện >= 2 lần
    vocab = Vocabulary(freq_threshold=2)
    vocab.build_vocabulary(captions)

    print(f"-> Kích thước từ điển (Vocab size): {len(vocab)} từ.")

    # Lưu từ điển ra file vocab.pkl
    with open("data/vocab.pkl", "wb") as f:
        pickle.dump(vocab, f)
    print("-> Đã tạo xong file data/vocab.pkl!")

if __name__ == "__main__":
    main()