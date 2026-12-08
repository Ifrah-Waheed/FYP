import io
import csv
import random
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

from PIL import Image

from backend.combined_data import Sample, fingerprint, group_samples, prepare


def sample(source, path, perceptual_hash, patient_id="", sha256=None):
    return Sample(source, path, 0, "test" if source == "original" else None, patient_id,
                  sha256 or path, perceptual_hash, 20, 10, "PNG")


class CombinedDatasetTests(unittest.TestCase):
    def test_perceptual_overlap_crosses_source_and_band_boundaries(self):
        rows = [
            sample("original", "original.png", "0000000000000000"),
            sample("aptos", "near.png", "0000100004002001"),
            sample("aptos", "different.png", "ffffffffffffffff"),
        ]
        self.assertEqual(
            [{row.image_path for row in group} for group in group_samples(rows)],
            [{"original.png", "near.png"}, {"different.png"}],
        )

    def test_patient_and_exact_links_merge_transitively(self):
        rows = [
            sample("original", "a.png", "0000000000000000", patient_id="same-patient"),
            sample("aptos", "b.png", "ffffffffffffffff", patient_id="same-patient", sha256="identical"),
            sample("aptos", "c.png", "fffeffffffffffff", sha256="identical"),
        ]
        self.assertEqual(list(group_samples(rows)), [rows])

    def test_fingerprint_decodes_image_and_preserves_native_dimensions(self):
        buffer = io.BytesIO()
        Image.new("RGB", (20, 10)).save(buffer, format="PNG")
        self.assertEqual(fingerprint(buffer.getvalue()), ("0000000000000000", 20, 10, "PNG"))

    def test_manifest_keeps_original_test_and_excludes_aptos_overlap(self):
        def image_bytes(seed):
            rng = random.Random(seed)
            with io.BytesIO() as raw:
                Image.frombytes("RGB", (16, 16), rng.randbytes(16 * 16 * 3)).save(raw, format="PNG")
                return raw.getvalue()

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original, aptos, labels = [root / name for name in ("original.zip", "train.zip", "train.csv")]
            with ZipFile(original, "w") as source:
                for index, split in enumerate(("test", "valid", "train")):
                    base = f"Diabetic Retinopathy/{split}"
                    source.writestr(base + "/annotations.csv", "Image name,Retinopathy grade\ncase.png,0\n")
                    source.writestr(base + "/images/case.png", image_bytes(index))
            with ZipFile(aptos, "w") as source, labels.open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerows([["id_code", "diagnosis"], ["original_overlap", 0]])
                source.writestr("original_overlap.png", image_bytes(0))
                for grade in range(5):
                    for case in range(4):
                        key = f"{grade}-{case}"
                        writer.writerow([key, grade])
                        source.writestr(f"{key}.png", image_bytes(100 + grade * 4 + case))
            audit = prepare(original, aptos, labels, root / "manifests", show_progress=False)
            with (root / "manifests/combined.csv").open(newline="", encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 23)
            self.assertEqual(len(audit["duplicate_groups"]), 1)
            self.assertNotIn("original_overlap.png", {row["image_path"] for row in rows})
            self.assertTrue(any(row["source"] == "original" and row["split"] == "test" for row in rows))
            for split, count in (("train", 10), ("valid", 5), ("test", 5)):
                self.assertEqual(sum(row["source"] == "aptos" and row["split"] == split for row in rows), count)
