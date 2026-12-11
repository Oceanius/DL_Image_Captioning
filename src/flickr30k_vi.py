"""Chuẩn bị Flickr30k tiếng Việt: tải -> chia split -> làm sạch -> vocab -> đặc trưng.

Nguồn: https://huggingface.co/datasets/ai-enthusiasm-community/Flickr30k (cc-by-4.0)
Bộ này chỉ có 1 split 'train' nên ta tự chia theo ảnh, seed cố định:
29.769 train / 1.014 val / 1.000 test (KHÔNG trùng split Karpathy).

Chạy:  python -m src.flickr30k_vi --backbone openai/clip-vit-base-patch32
"""
import argparse
import json
import random
from pathlib import Path

HF_SOURCE = "ai-enthusiasm-community/Flickr30k"
PROJECT_ROOT = Path(__file__).resolve().parent.parent
FEATURE_FILES = {
    "resnet50": "features_resnet50.pt",
    "openai/clip-vit-base-patch32": "features_clip_vit_b32.pt",
}


def split_ids(ids, seed=42, n_val=1014, n_test=1000):
    """Chia danh sách id ảnh thành train/val/test, không trùng ảnh."""
    ids = sorted(ids)
    random.Random(seed).shuffle(ids)
    return {
        "test": ids[:n_test],
        "val": ids[n_test:n_test + n_val],
        "train": ids[n_test + n_val:],
    }


def download(data_dir, seed=42):
    """Tải parquet, ghi ảnh gốc ra data_dir/images và 3 file {split}_data.json."""
    data_dir = Path(data_dir)
    if all((data_dir / f"{s}_data.json").exists() for s in ("train", "val", "test")):
        print("Flickr30k-vi đã sẵn sàng, bỏ qua bước tải.")
        return

    from datasets import Image, load_dataset

    img_dir = data_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    ds = load_dataset(HF_SOURCE, split="train")
    ds = ds.cast_column("image", Image(decode=False))  # giữ nguyên bytes, không nén lại
    ds = ds.remove_columns(["caption_en", "caption_uid"])

    captions = {}
    for row in ds:
        image_id = int(row["image_uid"])
        (img_dir / f"{image_id}.jpg").write_bytes(row["image"]["bytes"])
        captions[image_id] = row["caption_vi"]

    for split, ids in split_ids(captions, seed=seed).items():
        payload = {
            "images": [{"id": i, "file_name": f"{i}.jpg"} for i in ids],
            "annotations": [{"image_id": i, "caption": c} for i in ids for c in captions[i]],
        }
        with open(data_dir / f"{split}_data.json", "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)
        print(f"{split:5s}: {len(ids)} ảnh / {len(payload['annotations'])} caption")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default=str(PROJECT_ROOT / "data" / "flickr30k_vi"))
    parser.add_argument("--backbone", choices=list(FEATURE_FILES),
                        default="openai/clip-vit-base-patch32")
    parser.add_argument("--batch_size", type=int, default=128)
    args = parser.parse_args()
    data_dir = Path(args.data_dir)

    download(data_dir)

    from src.clean_annotations import main as clean
    from src.vocab import Vocabulary

    if not all((data_dir / f"{s}_clean.json").exists() for s in ("train", "val", "test")):
        clean(data_dir=data_dir)

    # Vocab chỉ xây từ tập train
    if not (data_dir / "vocab.json").exists():
        with open(data_dir / "train_clean.json", encoding="utf-8") as f:
            train = json.load(f)
        vocab = Vocabulary(freq_threshold=2)
        vocab.build_vocabulary([a["caption"] for a in train["annotations"]], pretokenized=True)
        vocab.save(data_dir / "vocab.json")
        print("Vocab size:", len(vocab))

    output = data_dir / FEATURE_FILES[args.backbone]
    if not output.exists():
        from src.extract_features import extract_and_save_dataset_features
        extract_and_save_dataset_features(
            json_paths=[str(data_dir / f"{s}_clean.json") for s in ("train", "val", "test")],
            image_dir=str(data_dir / "images"),
            output_file=str(output),
            backbone_name=args.backbone,
            batch_size=args.batch_size,
        )


if __name__ == "__main__":
    main()
