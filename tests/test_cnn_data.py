import unittest
from io import BytesIO
from zipfile import ZipFile

from backend.train_cnn import PREFIX, read_splits


class CNNDataTests(unittest.TestCase):
    def test_duplicates_preserve_test_then_validation_and_drop_conflicting_labels(self):
        storage = BytesIO()
        datasets = {
            "test": [("first.jpg", 2, b"test duplicate"), ("conflict.jpg", 3, b"conflicting label")],
            "valid": [("different_name.png", 2, b"test duplicate"), ("unique.jpg", 1, b"validation copy")],
            "train": [("copy.jpg", 1, b"validation copy"), ("conflict.jpg", 4, b"conflicting label"),
                      ("unique.jpg", 0, b"train only")],
        }
        with ZipFile(storage, "w") as archive:
            for split, rows in datasets.items():
                base = f"{PREFIX}/{split}"
                csv = "Image name,Retinopathy grade,Caption\n"
                for name, grade, contents in rows:
                    csv += f"{name},{grade},ignored\n"
                    archive.writestr(f"{base}/images/{name}", contents)
                archive.writestr(f"{base}/annotations.csv", csv)
        with ZipFile(storage) as archive:
            splits, excluded = read_splits(archive)
        self.assertEqual(excluded, 4)
        self.assertEqual({split: [grade for _, grade in rows] for split, rows in splits.items()},
                         {"test": [2], "valid": [1], "train": [0]})
