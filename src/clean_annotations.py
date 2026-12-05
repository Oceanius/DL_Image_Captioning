import json
import random
import re
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

from pyvi import ViTokenizer


CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent if CURRENT_DIR.name == "src" else CURRENT_DIR
DATA_DIR = PROJECT_ROOT / "data"


def clean_text_pipeline(text: str) -> str:
    """Chuẩn hóa caption: NFC -> lowercase -> bỏ dấu câu -> gộp khoảng trắng."""
    if not isinstance(text, str):
        return ""

    text = unicodedata.normalize("NFC", text).lower()
    text = re.sub(r"[\t\n\r]+", " ", text)
    text = "".join(
        " " if unicodedata.category(char).startswith("P") else char
        for char in text
    )
    return re.sub(r"\s+", " ", text).strip()


def process_raw_split(
    raw_json_path: Path,
    min_syllables: int = 3,
    max_captions_per_image: int = 5,
    min_captions_per_image: int = 1,
    id_prefix: Optional[str] = None,
) -> Dict[str, Any]:
    """Đọc JSON KTVIC/UIT-ViIC, làm sạch và tách từ ghép bằng PyVi."""
    if not raw_json_path.exists():
        raise FileNotFoundError(f"Không tìm thấy file: {raw_json_path}")

    with raw_json_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    id2image: Dict[Any, Dict[str, Any]] = {}
    for img in data.get("images", []):
        fname = img.get("file_name") or img.get("filename")
        if "id" in img and fname:
            norm_id = f"{id_prefix}_{img['id']}" if id_prefix else img["id"]
            id2image[img["id"]] = {
                "id": norm_id,
                "file_name": fname
            }

    id2captions = defaultdict(list)
    for ann in data.get("annotations", []):
        img_id = ann.get("image_id")
        if img_id not in id2image:
            continue

        cleaned = clean_text_pipeline(ann.get("caption", ""))
        if len(cleaned.split()) < min_syllables:
            continue

        id2captions[img_id].append(cleaned)

    valid_images = []
    valid_annotations = []

    for img_id, img_info in id2image.items():
        # Loại trùng và giới hạn số caption/ảnh
        caps = list(dict.fromkeys(id2captions.get(img_id, [])))[:max_captions_per_image]
        if len(caps) < min_captions_per_image:
            continue

        tokenized_caps = []
        for cap in caps:
            tok = re.sub(r"\s+", " ", ViTokenizer.tokenize(cap)).strip()
            if tok:
                tokenized_caps.append(tok)

        if len(tokenized_caps) >= min_captions_per_image:
            valid_images.append(img_info)
            for tok in tokenized_caps:
                valid_annotations.append({
                    "image_id": img_info["id"],
                    "caption": tok
                })

    return {"images": valid_images, "annotations": valid_annotations}


def split_train_val(
    cleaned_data: Dict[str, Any],
    val_ratio: float = 0.1,
    seed: int = 42
) -> tuple[Dict[str, Any], Dict[str, Any]]:
    """Chia train/val theo image_id để đảm bảo không trùng ảnh giữa 2 tập."""
    images = cleaned_data["images"]
    annotations = cleaned_data["annotations"]

    img_ids = [img["id"] for img in images]
    rng = random.Random(seed)
    rng.shuffle(img_ids)

    val_size = max(1, int(len(img_ids) * val_ratio))
    val_ids = set(img_ids[:val_size])

    train_imgs = [img for img in images if img["id"] not in val_ids]
    val_imgs = [img for img in images if img["id"] in val_ids]

    train_anns = [ann for ann in annotations if ann["image_id"] not in val_ids]
    val_anns = [ann for ann in annotations if ann["image_id"] in val_ids]

    return (
        {"images": train_imgs, "annotations": train_anns},
        {"images": val_imgs, "annotations": val_anns}
    )


def save_json(data: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"Đã lưu {path.name}: {len(data['images'])} ảnh, {len(data['annotations'])} caption")


def main(
    data_dir: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    val_ratio: float = 0.1,
    min_syllables: int = 3,
    max_captions: int = 5,
    min_captions_train: int = 3,
    min_captions_test: int = 1,
    id_prefix: Optional[str] = None,
    seed: int = 42,
) -> None:
    data_dir = Path(data_dir) if data_dir is not None else DATA_DIR
    out_dir = Path(output_dir) if output_dir is not None else data_dir
    train_raw = data_dir / "train_data.json"
    val_raw = data_dir / "val_data.json"
    test_raw = data_dir / "test_data.json"

    print(f"1. Đang xử lý tập train: {train_raw}...")
    train_data = process_raw_split(
        train_raw,
        min_syllables=min_syllables,
        max_captions_per_image=max_captions,
        min_captions_per_image=min_captions_train,
        id_prefix=id_prefix,
    )
    if val_raw.exists():
        print(f"   Dùng tập val gốc: {val_raw}")
        val_data = process_raw_split(
            val_raw,
            min_syllables=min_syllables,
            max_captions_per_image=max_captions,
            min_captions_per_image=min_captions_train,
            id_prefix=id_prefix,
        )
    else:
        train_data, val_data = split_train_val(train_data, val_ratio=val_ratio, seed=seed)

    save_json(train_data, out_dir / "train_clean.json")
    save_json(val_data, out_dir / "val_clean.json")

    if test_raw.exists():
        print(f"\n2. Đang xử lý tập test: {test_raw}...")
        test_data = process_raw_split(
            test_raw,
            min_syllables=min_syllables,
            max_captions_per_image=max_captions,
            min_captions_per_image=min_captions_test,
            id_prefix=id_prefix,
        )
        save_json(test_data, out_dir / "test_clean.json")

    print("\nHOÀN TẤT LÀM SẠCH DỮ LIỆU!")


if __name__ == "__main__":
    main()