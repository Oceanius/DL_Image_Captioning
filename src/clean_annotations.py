import json
import random
import re
import shutil
import unicodedata
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.request import urlretrieve
from zipfile import ZipFile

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


def prepare_dataset(
    dataset_name: str,
    data_dir: Path,
    work_dir: Optional[Path] = None,
) -> None:
    """Tải và sắp xếp dữ liệu thô (UIT-ViIC / KTVIC) vào data_dir/{train,val,test}_data.json + thư mục ảnh."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    work_dir = Path(work_dir) if work_dir is not None else data_dir.parent

    if dataset_name == "ktvic":
        img_dst = data_dir / "images"
        if (data_dir / "train_data.json").exists() and (data_dir / "test_data.json").exists() and img_dst.exists() and any(img_dst.iterdir()):
            print("Dữ liệu KTVIC đã sẵn sàng, bỏ qua bước tải.")
            return

        kaggle_input = Path("/kaggle/input")
        if kaggle_input.exists() and list(kaggle_input.rglob("*.json")):
            raw_ktvic = kaggle_input
        else:
            import gdown

            raw_ktvic = work_dir / "ktvic_raw"
            raw_ktvic.mkdir(parents=True, exist_ok=True)
            print("Đang tải KTVIC từ Google Drive...")
            downloaded = gdown.download_folder(
                id="16e8cd3AKusPS1H-h55JModiINM0og-ke",
                output=str(raw_ktvic),
                quiet=False,
                remaining_ok=True,
            )
            if not downloaded:
                raise RuntimeError(
                    "Không tải được KTVIC từ Google Drive (hết lượt tải hoặc chưa bật Internet). "
                    "Hãy upload KTVIC thành Kaggle Dataset và Add Input; hàm này sẽ tự nhận."
                )
            for zpath in raw_ktvic.rglob("*.zip"):
                print(f"Đang giải nén {zpath.name}...")
                with ZipFile(zpath) as z:
                    z.extractall(raw_ktvic)

        jsons = list(raw_ktvic.rglob("*.json"))
        assert jsons, f"Không tìm thấy file JSON nào trong {raw_ktvic}."
        for split in ("train", "val", "test"):
            match = next((p for p in jsons if split in p.stem.lower()), None)
            if match:
                shutil.copy(match, data_dir / f"{split}_data.json")
                print(f"Đã copy {match.name} -> {split}_data.json")

        img_dst.mkdir(parents=True, exist_ok=True)
        img_count = 0
        for p in raw_ktvic.rglob("*"):
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                target = img_dst / p.name
                if not target.exists():
                    shutil.copy(p, target)
                img_count += 1
        print(f"Đã chuẩn bị KTVIC tại: {data_dir} ({img_count} ảnh)")
        if not (data_dir / "val_data.json").exists():
            print("Lưu ý: KTVIC chưa có val_data.json — run_clean_annotations() sẽ tự chia 90/10 train/val theo image_id.")
        return

    if dataset_name == "flickr30k_vi":
        img_dst = data_dir / "images"
        if (
            all((data_dir / f"{n}_data.json").exists() for n in ("train", "val", "test"))
            and img_dst.exists()
            and any(img_dst.iterdir())
        ):
            print("Dữ liệu Flickr30k-Vi đã sẵn sàng, bỏ qua bước tải.")
            return

        try:
            from datasets import load_dataset
        except ImportError as exc:
            raise ImportError(
                "Thiếu thư viện datasets. Cài bằng: pip install datasets"
            ) from exc
        from io import BytesIO
        from PIL import Image

        hf_repo = "ai-enthusiasm-community/Flickr30k"
        hf_rev = "236302145e61f12daaf86461703ad3bc94f814ef"
        print(f"Đang tải Flickr30k-Vi từ HuggingFace ({hf_repo})...")
        ds = load_dataset(hf_repo, revision=hf_rev, split="train")

        total = len(ds)
        val_size = int(total * 0.05)
        test_size = int(total * 0.05)
        train_size = total - val_size - test_size

        indices = list(range(total))
        random.Random(42).shuffle(indices)

        img_dst.mkdir(parents=True, exist_ok=True)
        splits = {
            name: {"images": [], "annotations": []}
            for name in ("train", "val", "test")
        }
        seen_ids = set()

        for pos, idx in enumerate(indices):
            row = ds[idx]
            image_uid = str(row.get("image_uid", "")).strip()
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", image_uid) or image_uid in seen_ids:
                continue
            seen_ids.add(image_uid)

            val = row.get("image")
            if isinstance(val, Image.Image):
                img = val.convert("RGB")
            elif isinstance(val, dict) and val.get("bytes") is not None:
                with Image.open(BytesIO(val["bytes"])) as im:
                    img = im.convert("RGB")
            elif isinstance(val, dict) and val.get("path"):
                with Image.open(val["path"]) as im:
                    img = im.convert("RGB")
            else:
                continue

            fname = f"{image_uid}.jpg"
            dest = img_dst / fname
            if not dest.exists():
                img.save(dest, format="JPEG", quality=95)

            split_name = (
                "train" if pos < train_size
                else "val" if pos < train_size + val_size
                else "test"
            )
            splits[split_name]["images"].append({"id": image_uid, "file_name": fname})
            for cap in (row.get("caption_vi") or []):
                if isinstance(cap, str) and cap.strip():
                    splits[split_name]["annotations"].append({
                        "image_id": image_uid,
                        "caption": cap,
                    })

        for name, d in splits.items():
            with open(data_dir / f"{name}_data.json", "w", encoding="utf-8") as f:
                json.dump(d, f, ensure_ascii=False)
            print(f"{name:5s}: {len(d['images'])} ảnh / {len(d['annotations'])} caption")
        return

    if dataset_name != "uit_viic":
        raise ValueError(f"Dataset không được hỗ trợ: {dataset_name}")

    train_img, test_img = data_dir / "train-images", data_dir / "public-test-images"
    if all((data_dir / f"{n}_data.json").exists() for n in ("train", "val", "test")) and train_img.exists() and test_img.exists():
        print("Dữ liệu UIT-ViIC đã sẵn sàng, bỏ qua bước tải.")
        return

    import gdown

    if list(Path("/kaggle/input").rglob("uitviic_captions_train2017.json")):
        raw = Path("/kaggle/input")
    else:
        raw = work_dir / "uitviic_raw"
        zip_path = work_dir / "uitviic.zip"
        if gdown.download(id="1YexKrE6o0UiJhFWpE8M5LKoe6-k3AiM4", output=str(zip_path), quiet=False) is None:
            raise RuntimeError(
                "Không tải được từ Google Drive (hết lượt tải hoặc chưa bật Internet). "
                "Hãy upload UIT-ViIC thành Kaggle Dataset và Add Input; hàm này sẽ tự nhận."
            )
        with ZipFile(zip_path) as z:
            z.extractall(raw)

    splits = {}
    for name in ("train", "val", "test"):
        with open(next(raw.rglob(f"uitviic_captions_{name}2017.json")), "r", encoding="utf-8") as f:
            splits[name] = json.load(f)

    local_images = {p.name: p for p in raw.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}}
    img_dir = {"train": train_img, "val": train_img, "test": test_img}
    urls, dests, missing = [], [], []
    for name, d in splits.items():
        for im in d["images"]:
            dest = img_dir[name] / im["file_name"]
            if dest.exists():
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            fname_only = Path(im["file_name"]).name
            if fname_only in local_images:
                shutil.copy(local_images[fname_only], dest)
            elif im.get("coco_url"):
                urls.append(im["coco_url"])
                dests.append(str(dest))
            else:
                missing.append(im["file_name"])
    if urls:
        print(f"Tải {len(urls)} ảnh còn thiếu từ coco_url ...")
        with ThreadPoolExecutor(16) as ex:
            list(ex.map(urlretrieve, urls, dests))
    missing += [d for d in dests if not Path(d).exists()]
    assert not missing, f"Thiếu {len(missing)} ảnh, ví dụ: {missing[:3]}"

    for name, d in splits.items():
        with open(data_dir / f"{name}_data.json", "w", encoding="utf-8") as f:
            json.dump({"images": d["images"], "annotations": d["annotations"]}, f, ensure_ascii=False)
        print(f"{name:5s}: {len(d['images'])} ảnh / {len(d['annotations'])} caption")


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