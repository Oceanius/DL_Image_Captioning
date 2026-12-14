import argparse
import json
import random
import re
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Tuple

from PIL import Image
from pyvi import ViTokenizer

from src.clean_annotations import clean_text_pipeline
from src.vocab import Vocabulary


DATASET_REPO = "ai-enthusiasm-community/Flickr30k"
DATASET_REVISION = "236302145e61f12daaf86461703ad3bc94f814ef"
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def split_sizes(
    total: int, validation_ratio: float, test_ratio: float
) -> Tuple[int, int, int]:
    if total < 3:
        raise ValueError("Cần ít nhất ba ảnh để tạo train/validation/test.")
    if validation_ratio <= 0 or test_ratio <= 0:
        raise ValueError("Tỷ lệ validation và test phải lớn hơn 0.")
    if validation_ratio + test_ratio >= 1:
        raise ValueError("Tổng tỷ lệ validation và test phải nhỏ hơn 1.")

    validation_size = int(total * validation_ratio)
    test_size = int(total * test_ratio)
    train_size = total - validation_size - test_size
    if min(train_size, validation_size, test_size) == 0:
        raise ValueError("Tỷ lệ split tạo ra tập rỗng; hãy tăng tỷ lệ hoặc số ảnh.")
    return train_size, validation_size, test_size


def _decode_image(value: Any) -> Image.Image:
    if isinstance(value, Image.Image):
        return value.convert("RGB")
    if isinstance(value, dict):
        if value.get("bytes") is not None:
            with Image.open(BytesIO(value["bytes"])) as image:
                return image.convert("RGB")
        if value.get("path"):
            with Image.open(value["path"]) as image:
                return image.convert("RGB")
    raise ValueError("Trường 'image' không chứa ảnh PIL hoặc bytes/path hợp lệ.")


def convert_row(row: Dict[str, Any]) -> Tuple[Dict[str, Any], List[Dict[str, Any]], Image.Image]:
    image_uid = str(row.get("image_uid", "")).strip()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", image_uid):
        raise ValueError(f"image_uid không hợp lệ: {image_uid!r}")

    raw_captions = row.get("caption_vi")
    if not isinstance(raw_captions, list):
        raise ValueError(f"caption_vi của ảnh {image_uid} phải là danh sách.")
    annotations: List[Dict[str, Any]] = []
    seen_captions = set()
    for raw_caption in raw_captions:
        if not isinstance(raw_caption, str):
            continue
        cleaned = clean_text_pipeline(raw_caption)
        if len(cleaned.split()) < 3 or cleaned in seen_captions:
            continue
        tokenized = re.sub(r"\s+", " ", ViTokenizer.tokenize(cleaned)).strip()
        if tokenized:
            seen_captions.add(cleaned)
            annotations.append({"image_id": image_uid, "caption": tokenized})
        if len(annotations) == 5:
            break

    if not annotations:
        raise ValueError(f"Không còn caption tiếng Việt hợp lệ cho ảnh {image_uid}.")

    image = _decode_image(row.get("image"))
    image_info = {"id": image_uid, "file_name": f"{image_uid}.jpg"}
    return image_info, annotations, image


def prepare_dataset(
    output_dir: Path,
    validation_ratio: float = 0.05,
    test_ratio: float = 0.05,
    seed: int = 42,
    revision: str = DATASET_REVISION,
) -> Dict[str, Dict[str, int]]:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError(
            "Thiếu thư viện datasets. Cài dependencies bằng: "
            "python -m pip install -r requirements.txt"
        ) from exc

    dataset = load_dataset(DATASET_REPO, revision=revision, split="train")
    return write_prepared_dataset(
        dataset=dataset,
        output_dir=output_dir,
        validation_ratio=validation_ratio,
        test_ratio=test_ratio,
        seed=seed,
        revision=revision,
    )


def write_prepared_dataset(
    dataset: Any,
    output_dir: Path,
    validation_ratio: float = 0.05,
    test_ratio: float = 0.05,
    seed: int = 42,
    revision: str = DATASET_REVISION,
) -> Dict[str, Dict[str, int]]:
    train_size, validation_size, _ = split_sizes(
        len(dataset), validation_ratio, test_ratio
    )
    shuffled_indices = list(range(len(dataset)))
    random.Random(seed).shuffle(shuffled_indices)

    output_dir = Path(output_dir)
    image_dir = output_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    split_names = ("train", "val", "test")
    split_data = {
        name: {"images": [], "annotations": []} for name in split_names
    }
    seen_image_ids = set()

    for position, row_index in enumerate(shuffled_indices):
        row = dataset[row_index]
        image_info, annotations, image = convert_row(row)
        image_uid = image_info["id"]
        if image_uid in seen_image_ids:
            raise ValueError(f"image_uid bị lặp trong nguồn dataset: {image_uid}")
        seen_image_ids.add(image_uid)
        image.save(image_dir / image_info["file_name"], format="JPEG", quality=95)

        if position < train_size:
            split_name = "train"
        elif position < train_size + validation_size:
            split_name = "val"
        else:
            split_name = "test"
        split_data[split_name]["images"].append(image_info)
        split_data[split_name]["annotations"].extend(annotations)

    counts: Dict[str, Dict[str, int]] = {}
    for split_name, data in split_data.items():
        output_path = output_dir / f"{split_name}_clean.json"
        output_path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        counts[split_name] = {
            "images": len(data["images"]),
            "captions": len(data["annotations"]),
        }

    train_captions = [
        annotation["caption"]
        for annotation in split_data["train"]["annotations"]
    ]
    vocabulary = Vocabulary(freq_threshold=2)
    vocabulary.build_vocabulary(train_captions, pretokenized=True)
    vocabulary.save(output_dir / "vocab.json")

    manifest = {
        "dataset": DATASET_REPO,
        "revision": revision,
        "seed": seed,
        "split_ratios": {
            "train": train_size / len(dataset),
            "validation": validation_size / len(dataset),
            "test": (len(dataset) - train_size - validation_size) / len(dataset),
        },
        "splits": counts,
        "vocabulary_size": len(vocabulary),
    }
    (output_dir / "dataset_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download and prepare Vietnamese Flickr30k from Hugging Face."
    )
    parser.add_argument(
        "--output-dir",
        default="data/flickr30k_vi",
        help="Output directory (default: data/flickr30k_vi).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-ratio", type=float, default=0.05)
    parser.add_argument("--test-ratio", type=float, default=0.05)
    parser.add_argument("--revision", default=DATASET_REVISION)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir
    counts = prepare_dataset(
        output_dir=output_dir,
        validation_ratio=args.validation_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
        revision=args.revision,
    )
    print(f"Prepared Vietnamese Flickr30k at: {output_dir}")
    for split_name, split_counts in counts.items():
        print(
            f"{split_name}: {split_counts['images']} images, "
            f"{split_counts['captions']} captions"
        )


if __name__ == "__main__":
    main()
