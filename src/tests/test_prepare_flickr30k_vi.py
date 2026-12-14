import unittest
import json
import tempfile
from pathlib import Path

from PIL import Image

from src.prepare_flickr30k_vi import (
    convert_row,
    split_sizes,
    write_prepared_dataset,
)


class Flickr30kPreparationTests(unittest.TestCase):
    def test_split_sizes_use_all_images_and_leave_nonempty_splits(self):
        self.assertEqual(split_sizes(100, 0.05, 0.05), (90, 5, 5))

        with self.assertRaises(ValueError):
            split_sizes(10, 0.5, 0.5)

    def test_convert_row_cleans_and_caps_captions_at_five(self):
        image_info, annotations, image = convert_row(
            {
                "image_uid": "000000000001",
                "caption_uid": ["caption-0"],
                "caption_vi": [
                    "Một người đang đi bộ trên đường.",
                    "Một người đang đi bộ trên đường.",
                    "Hai người đang ngồi trong công viên.",
                    "Một chiếc xe đang chạy trên phố.",
                    "Người phụ nữ đang đọc một quyển sách.",
                    "Một gia đình đang cùng nhau ăn tối.",
                    "Một đứa trẻ đang chơi bóng ngoài sân.",
                    "Một người đàn ông đang nấu ăn trong bếp.",
                ],
                "image": Image.new("RGB", (4, 4), color="white"),
            }
        )

        self.assertEqual(image_info, {
            "id": "000000000001",
            "file_name": "000000000001.jpg",
        })
        self.assertEqual(len(annotations), 5)
        self.assertTrue(all(item["image_id"] == image_info["id"] for item in annotations))
        self.assertEqual(image.mode, "RGB")

    def test_write_prepared_dataset_saves_disjoint_splits_and_vocabulary(self):
        rows = [
            {
                "image_uid": f"{image_id:012d}",
                "caption_uid": [f"{image_id}-{caption_id}" for caption_id in range(5)],
                "caption_vi": [
                    f"Hai người đang đi bộ trên đường phố số {image_id}."
                    for _ in range(5)
                ],
                "image": Image.new("RGB", (4, 4), color="white"),
            }
            for image_id in range(20)
        ]

        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir)
            counts = write_prepared_dataset(rows, output_dir, seed=13)

            self.assertEqual(
                counts,
                {
                    "train": {"images": 18, "captions": 18},
                    "val": {"images": 1, "captions": 1},
                    "test": {"images": 1, "captions": 1},
                },
            )
            split_ids = []
            for split in ("train", "val", "test"):
                split_data = json.loads(
                    (output_dir / f"{split}_clean.json").read_text(encoding="utf-8")
                )
                split_ids.append({image["id"] for image in split_data["images"]})
            self.assertFalse(split_ids[0] & split_ids[1])
            self.assertFalse(split_ids[0] & split_ids[2])
            self.assertFalse(split_ids[1] & split_ids[2])
            self.assertTrue((output_dir / "vocab.json").is_file())
            self.assertTrue((output_dir / "dataset_manifest.json").is_file())
            self.assertEqual(len(list((output_dir / "images").glob("*.jpg"))), 20)


if __name__ == "__main__":
    unittest.main()
