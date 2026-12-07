import unittest

import cv2
import numpy as np
from PIL import Image

from backend.image_quality import quality_check, variance_of_laplacian
from backend.enhancement import assess_with_enhancement, gamma_correct


def circular_fixture(*, contrast: int = 32, blur_radius: int = 0) -> Image.Image:
    """Make a textured circular field to exercise geometry independently of anatomy."""
    y, x = np.indices((512, 512))
    field = (x - 256) ** 2 + (y - 256) ** 2 < 200 ** 2
    texture = (100 + contrast * (x % 24 < 12)).astype(np.uint8)
    if blur_radius:
        texture = cv2.GaussianBlur(texture, (0, 0), blur_radius)
    return Image.fromarray(np.where(field, texture, 0).astype(np.uint8))


class ImageQualityTests(unittest.TestCase):
    def test_sharpness_is_zero_for_flat_region_and_drops_when_blurred(self):
        gray = np.tile(np.array([40, 160], dtype=np.uint8).repeat(8), (48, 4))
        region = np.ones(gray.shape, dtype=bool)
        blurred = cv2.GaussianBlur(gray, (0, 0), 3)
        self.assertEqual(variance_of_laplacian(np.full_like(gray, 100), region), 0)
        self.assertGreater(variance_of_laplacian(gray, region), variance_of_laplacian(blurred, region))

    def test_clear_dull_blurred_and_rectangular(self):
        clear = quality_check(circular_fixture())
        self.assertTrue(all(check["passed"] for check in clear["checks"].values()))
        for image, reason in ((circular_fixture(contrast=3), "Contrast"),
                              (circular_fixture(blur_radius=2), "blurred")):
            report = quality_check(image)
            self.assertTrue(report["checks"]["fundus_check"]["passed"])
            self.assertFalse(report["checks"]["quality_metrics"]["passed"])
            self.assertIn(reason, report["checks"]["quality_metrics"]["reason"])
        rectangle = quality_check(Image.new("RGB", (512, 512), (120, 120, 120)))
        self.assertFalse(rectangle["checks"]["fundus_check"]["passed"])
        self.assertIsNone(rectangle["checks"]["quality_metrics"]["passed"])


class EnhancementTests(unittest.TestCase):
    def test_gamma_preserves_endpoints_and_adjusts_midtones(self):
        pixels = np.array([[0, 100, 255]], dtype=np.uint8)
        brighter = gamma_correct(pixels, 0.8)
        darker = gamma_correct(pixels, 1.2)
        self.assertEqual(brighter[0, [0, 2]].tolist(), [0, 255])
        self.assertEqual(darker[0, [0, 2]].tolist(), [0, 255])
        self.assertGreater(brighter[0, 1], pixels[0, 1])
        self.assertLess(darker[0, 1], pixels[0, 1])

    def test_dull_image_improves_but_can_still_fail(self):
        result = assess_with_enhancement(circular_fixture(contrast=8))
        repair = result.report["enhancement"]
        self.assertEqual([step["name"] for step in repair["steps"]], ["CLAHE"])
        self.assertGreater(repair["after"]["metrics"]["contrast"], repair["before"]["metrics"]["contrast"])
        self.assertEqual(result.report["decision"], "rejected_after_enhancement")
        self.assertIn("Contrast", result.report["issues"][0])

    def test_dark_image_recovers_with_gamma(self):
        field = np.asarray(circular_fixture(contrast=12)).copy()
        field[field > 0] -= 71
        original = Image.fromarray(field)
        result = assess_with_enhancement(original)
        self.assertEqual(result.report["decision"], "enhanced_accepted")
        self.assertEqual(result.report["enhancement"]["steps"][0]["name"], "Brightening gamma")
        np.testing.assert_array_equal(np.asarray(original), field)

    def test_uneven_lighting_gets_background_correction(self):
        field = np.asarray(circular_fixture(contrast=25))
        uneven = np.where(field > 0, field + 0.28 * np.arange(field.shape[1]) - 40, 0).astype(np.uint8)
        result = assess_with_enhancement(Image.fromarray(uneven))
        repair = result.report["enhancement"]
        self.assertEqual([step["name"] for step in repair["steps"]], ["Illumination correction"])
        self.assertEqual(result.report["decision"], "enhanced_accepted")
        self.assertLess(repair["after"]["metrics"]["illumination_variation"], repair["before"]["metrics"]["illumination_variation"])

    def test_severe_blur_and_good_inputs_skip_enhancement(self):
        for radius, outcome in ((0, "good"), (4, "unsuitable")):
            result = assess_with_enhancement(circular_fixture(blur_radius=radius))
            self.assertEqual(result.report["decision"], outcome)
            self.assertIsNone(result.enhanced)
        self.assertIn("severely blurred", result.report["issues"][0])

    def test_mild_blur_selects_sharpening(self):
        y, x = np.indices((512, 512))
        field = (x - 256) ** 2 + (y - 256) ** 2 < 200 ** 2
        texture = cv2.GaussianBlur(np.where(x % 24 < 12, 132, 100).astype(np.uint8), (0, 0), 1.2)
        result = assess_with_enhancement(Image.fromarray(np.where(field, texture, 0).astype(np.uint8)))
        self.assertEqual(result.report["decision"], "enhanced_accepted")
        self.assertEqual(result.report["enhancement"]["steps"][0]["name"], "Limited unsharp masking")

    def test_noise_selects_bilateral_filter(self):
        source = np.asarray(circular_fixture())
        noise = np.random.default_rng(42).normal(0, 4, source.shape)
        image = Image.fromarray(np.where(source > 0, np.clip(source + noise, 0, 255), 0).astype(np.uint8))
        result = assess_with_enhancement(image)
        comparison = result.report["enhancement"]
        self.assertEqual(result.report["decision"], "enhanced_accepted")
        self.assertEqual(comparison["steps"][0]["name"], "Mild denoising")
        self.assertLess(comparison["after"]["metrics"]["noise_residual"], comparison["before"]["metrics"]["noise_residual"])

    def test_border_crop_retains_retinal_pixels_and_cannot_rescue_severe_blur(self):
        for radius, expected in ((0, "enhanced_accepted"), (4, "unsuitable")):
            source = circular_fixture(blur_radius=radius)
            padded = Image.new("L", (650, 650))
            padded.paste(source, (69, 69))
            original = padded.tobytes()
            result = assess_with_enhancement(padded)
            self.assertEqual(result.report["decision"], expected)
            self.assertEqual(padded.tobytes(), original)
            if radius:
                self.assertIsNone(result.enhanced)
                continue
            self.assertEqual(result.report["enhancement"]["steps"][0]["name"], "Black-border crop")
            self.assertLess(result.enhanced.width, padded.width)
            self.assertEqual(np.count_nonzero(np.asarray(result.enhanced.convert("L"))),
                             np.count_nonzero(np.asarray(padded)))

    def test_border_crop_refuses_to_remove_an_illuminated_region(self):
        padded = Image.new("L", (650, 650))
        padded.paste(circular_fixture(), (69, 69))
        padded.paste(110, (0, 0, 45, 45))
        result = assess_with_enhancement(padded)
        self.assertEqual(result.report["decision"], "unsuitable")
        self.assertIsNone(result.enhanced)
