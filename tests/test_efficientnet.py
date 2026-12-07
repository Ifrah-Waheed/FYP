import unittest
from base64 import b64decode
from io import BytesIO

from PIL import Image


class EfficientNetTests(unittest.TestCase):
    def test_padding_alignment_and_gradcam_leave_scores_unchanged(self):
        try:
            import torch
            from backend.efficientnet import EfficientNetInference, build_model, padded_pixels
        except ImportError:
            self.skipTest("EfficientNet requires PyTorch and TorchVision.")
        torch.manual_seed(42)
        old_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, old_threads)
        torch.set_num_threads(2)
        image = Image.effect_noise((384, 192), 75).convert("RGB")
        self.assertEqual(padded_pixels(image)[1], (0, 60, 240, 180))
        service = EfficientNetInference.__new__(EfficientNetInference)
        service.model = build_model().eval().requires_grad_(False)
        service.minimum_score = 0
        baseline = service.run(image, explain=False)
        explained = service.run(image)
        self.assertEqual(explained["dr"], baseline["dr"])
        for data in explained["_gradcam"].values():
            with Image.open(BytesIO(b64decode(data))) as artifact:
                self.assertEqual(artifact.size, image.size)
