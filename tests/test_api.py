import os
import tempfile
import unittest
from base64 import b64encode
from io import BytesIO
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw
from sqlalchemy.exc import IntegrityError

# Set configuration before importing the application. Each test gets isolated records.
workspace = tempfile.TemporaryDirectory(prefix="retinacare-api-")
os.environ.update(RETINACARE_DATA_DIR=workspace.name, RETINACARE_DEMO="true",
                  RETINACARE_ADMIN_EMAIL="technical@example.test",
                  RETINACARE_MIN_IMAGE_SIDE_PX="160", RETINACARE_LOW_RESOLUTION_WARN_SIDE_PX="224",
                  RETINACARE_DEV_RESET="true", RETINACARE_SECURE_COOKIE="false",
                  RETINACARE_CNN_CHECKPOINT="", RETINACARE_DINO_CHECKPOINT="")

from backend.auth import password_hash
from backend.db import Session, User, engine
from backend.main import app
from backend.screening import prediction

PASSWORD = "test-password-123"


def register(client, email):
    return client.post("/api/auth/register", json={"email": email, "name": "Test member", "password": PASSWORD})


def test_image(flat=False, size=300):
    image = Image.new("RGB", (size, size), "black")
    if not flat:
        texture = Image.new("RGB", (size, size), (100, 98, 96))
        draw = ImageDraw.Draw(texture)
        for x in range(0, size, 24):
            draw.rectangle((x, 0, x + 10, size), fill=(138, 129, 117))
        mask = Image.new("L", (size, size))
        ImageDraw.Draw(mask).ellipse((size // 10, size // 10, size * 9 // 10, size * 9 // 10), fill=255)
        image.paste(texture, mask=mask)
    stream = BytesIO()
    image.save(stream, "PNG")
    return stream.getvalue()


def upload(client, raw, consent="true"):
    return client.post("/api/screenings", files={"file": ("example.jpg", raw, "image/jpeg")},
                       data={"eye": "left", "consent": consent})


class RetinaCareTests(unittest.TestCase):
    def setUp(self):
        self.owner = self.enterContext(TestClient(app))
        self.other = self.enterContext(TestClient(app))
        suffix = self._testMethodName
        self.email = f"{suffix}@example.test"
        response = register(self.owner, self.email)
        self.assertEqual(response.status_code, 201, response.text)

    def test_session_and_recovery(self):
        self.assertIn("HttpOnly", register(self.other, "extra@example.test").headers["set-cookie"])
        self.assertEqual(self.owner.get("/api/me").json()["email"], self.email)
        self.assertEqual(self.other.post("/api/auth/login",
                                        json={"email": self.email, "password": PASSWORD, "role": "admin"}).status_code, 401)
        self.assertEqual(self.owner.post("/api/auth/login",
                                        json={"email": self.email, "password": PASSWORD, "role": "user"}).status_code, 200)
        self.assertEqual(register(self.owner, self.email).status_code, 409)
        invalid = self.other.post("/api/auth/login", json={"email": self.email, "password": "short"})
        self.assertEqual(invalid.status_code, 422)
        self.assertNotIn('"input"', invalid.text)
        token = self.owner.post("/api/auth/forgot", json={"email": self.email}).json()["token"]
        body = {"token": token, "password": "updated-password-123"}
        self.assertEqual(self.owner.post("/api/auth/reset", json=body).status_code, 204)
        self.assertEqual(self.owner.post("/api/auth/reset", json=body).status_code, 400)
        self.assertEqual(self.owner.get("/api/me").status_code, 401)
        self.assertEqual(self.owner.post("/api/auth/login", json={"email": self.email, "password": body["password"]}).status_code, 200)
        self.assertEqual(self.owner.post("/api/auth/logout").status_code, 204)
        self.assertEqual(self.owner.get("/api/me").status_code, 401)

    def test_ownership_and_admin_boundaries(self):
        self.assertEqual(register(self.other, "technical@example.test").status_code, 409)
        raw = test_image()
        prediction_with_heatmap = prediction("assessed", "CNN output.", [.01, .01, .9, .04, .04])
        prediction_with_heatmap["_gradcam"] = {kind: b64encode(raw).decode() for kind in ("heatmap", "overlay")}
        with patch("backend.main.inference.run", return_value=prediction_with_heatmap):
            result = upload(self.owner, raw).json()
        base = "/api/screenings/" + result["id"]
        self.assertEqual(self.owner.get(base + "/image").content, raw)
        self.assertEqual(self.owner.get(base + "/image").headers["content-type"], "image/png")
        self.assertEqual(self.other.get(base + "/image").status_code, 401)
        self.assertEqual(register(self.other, "isolated@example.test").status_code, 201)
        for route in ("", "/image", "/report", "/gradcam/heatmap"):
            self.assertEqual(self.other.get(base + route).status_code, 404)
        self.assertEqual(self.other.post(base + "/retry").status_code, 404)
        self.assertEqual(self.other.get("/api/screenings").json(), [])
        other_result = upload(self.other, raw).json()
        self.assertEqual([row["id"] for row in self.owner.get("/api/screenings").json()], [result["id"]])
        self.assertEqual([row["id"] for row in self.other.get("/api/screenings").json()], [other_result["id"]])
        self.assertEqual(self.other.get("/api/admin/users").status_code, 403)
        self.assertEqual(self.other.get("/api/admin/audit").status_code, 403)
        admin_base = f"/api/admin/screenings/{result['id']}"
        for route in ("", "/image", "/report", "/gradcam/heatmap"):
            self.assertEqual(self.other.get(admin_base + route).status_code, 403)
        self.assertEqual(self.other.get("/api/admin/screenings").status_code, 403)
        admin_email = "technical@example.test"
        with Session() as db:
            db.add(User(email=admin_email, name="Technical", password=password_hash(PASSWORD), role="admin"))
            db.commit()
        admin = self.enterContext(TestClient(app))
        self.assertEqual(admin.post("/api/auth/login", json={"email": admin_email, "password": PASSWORD, "role": "user"}).status_code, 401)
        self.assertEqual(admin.post("/api/auth/login", json={"email": admin_email, "password": PASSWORD, "role": "admin"}).status_code, 200)
        with patch("backend.auth.ADMIN_EMAIL", "different-admin@example.test"):
            self.assertEqual(admin.get("/api/admin/users").status_code, 401)
            self.assertEqual(admin.post("/api/auth/login",
                                        json={"email": admin_email, "password": PASSWORD}).status_code, 401)
        operations = admin.get("/api/admin/screenings").json()
        row = next(row for row in operations if row["id"] == result["id"])
        self.assertNotIn("user_id", row)
        self.assertNotIn("image_url", row)
        self.assertNotIn("prediction", row)
        self.assertIn(other_result["id"], [entry["id"] for entry in operations])
        detail = admin.get(admin_base).json()
        self.assertEqual(detail["owner"]["email"], self.email)
        self.assertEqual(detail["prediction"]["dr"]["grade"], 2)
        self.assertEqual(admin.get(detail["image_url"]).content, raw)
        self.assertEqual(admin.get(detail["prediction"]["heatmap"]["image_url"]).content, raw)
        self.assertTrue(admin.get(admin_base + "/report").content.startswith(b"%PDF-"))
        admin_id = admin.get("/api/me").json()["id"]
        self.assertEqual(admin.patch(f"/api/admin/users/{admin_id}", json={"active": False}).status_code, 403)
        self.assertEqual(admin.get(base + "/image").status_code, 403)
        self.assertEqual(admin.get(base + "/report").status_code, 403)
        user_id = self.owner.get("/api/me").json()["id"]
        self.assertEqual(self.owner.get("/api/me").json()["role"], "user")
        self.assertEqual(admin.patch(f"/api/admin/users/{user_id}",
                                     json={"active": True, "role": "admin"}).status_code, 409)
        with Session() as db:
            db.add(User(email="second-admin@example.test", name="Second admin",
                        password=password_hash(PASSWORD), role="admin"))
            with self.assertRaises(IntegrityError):
                db.commit()
        self.assertEqual(admin.patch(f"/api/admin/users/{user_id}", json={"active": False}).status_code, 200)
        event = admin.get("/api/admin/audit").json()[0]
        self.assertEqual((event["actor_id"], event["action"], event["target"]),
                         (admin_id, "Account updated", f"Account #{user_id}"))
        self.assertEqual(self.owner.get(base).status_code, 401)

    def test_validation_and_quality_gate(self):
        with patch("backend.main.inference.run") as cnn, patch("backend.main.dino_inference") as dino:
            for flat in (False, True):
                response = self.owner.post("/api/screenings/quality",
                                           files={"file": ("preview.png", test_image(flat=flat), "image/png")})
                self.assertEqual(response.status_code, 200, response.text)
                preview = response.json()
                self.assertEqual(preview["status"] == "unsuitable", flat)
                self.assertTrue(preview["checks"]["file_validation"]["passed"])
                self.assertEqual(preview["checks"]["fundus_check"]["passed"], not flat)
                self.assertEqual(preview["checks"]["quality_metrics"]["passed"], None if flat else True)
            cnn.assert_not_called()
            dino.run.assert_not_called()
        self.assertEqual(self.owner.get("/api/screenings").json(), [])
        invalid = upload(self.owner, b"invalid")
        self.assertEqual(invalid.status_code, 422)
        self.assertFalse(invalid.json()["quality"]["checks"]["file_validation"]["passed"])
        stream = BytesIO()
        Image.new("RGB", (300, 300)).save(stream, "WEBP")
        self.assertEqual(upload(self.owner, stream.getvalue()).status_code, 422)
        self.assertEqual(upload(self.owner, test_image(size=128)).status_code, 422)
        self.assertEqual(upload(self.owner, test_image(), consent="false").status_code, 422)
        self.assertEqual(upload(self.owner, bytes(10 * 1024 * 1024 + 1)).status_code, 413)
        with patch("backend.main.inference.run") as run_model, patch("backend.main.dino_inference") as dino:
            response = upload(self.owner, test_image(flat=True))
            run_model.assert_not_called()
            dino.run.assert_not_called()
        self.assertEqual(response.status_code, 201, response.text)
        row = response.json()
        self.assertEqual(row["quality"]["status"], "unsuitable")
        self.assertEqual(row["processing_status"], "rejected")
        self.assertIsNone(row["prediction"]["dr"]["grade"])
        self.assert_pdf(row["id"], b"No disease assessment was performed.", b"Image not suitable")

    def test_enhancement_preview_and_inference_input_policy(self):
        from tests.test_image_quality import circular_fixture

        fixture = circular_fixture(contrast=12).point(lambda value: value - 71 if value else 0)
        stream = BytesIO()
        fixture.save(stream, "PNG")
        raw = stream.getvalue()
        preview = self.owner.post("/api/screenings/quality", files={"file": ("dark.png", raw, "image/png")}).json()
        self.assertEqual(preview["decision"], "enhanced_accepted")
        self.assertTrue(preview["enhanced_image_url"].startswith("data:image/jpeg;base64,"))
        self.assertEqual(self.owner.get("/api/screenings").json(), [])
        with patch("backend.main.inference.run", return_value=prediction("unavailable", "Test")) as infer:
            for use_enhanced in (False, True):
                with patch("backend.main.USE_ENHANCED_FOR_INFERENCE", use_enhanced):
                    row = upload(self.owner, raw).json()
                self.assertEqual(row["quality"]["decision"], "enhanced_accepted")
                self.assertEqual(row["quality"]["inference_input"], "enhanced" if use_enhanced else "original")
                self.assertEqual(infer.call_args.args[0].tobytes() == fixture.convert("RGB").tobytes(), not use_enhanced)
                self.assertNotIn("_enhanced_jpeg", row["quality"])
                url = row["quality"]["enhanced_image_url"]
                self.assertEqual(self.owner.get(url).headers["content-type"], "image/jpeg")
                self.assertEqual(self.other.get(url).status_code, 401)
                self.assert_pdf(row["id"], b"Brightening gamma", b"Before and after quality metrics")

    def test_jfif_resolution_reject_and_warning_use_native_size(self):
        from tests.test_image_quality import circular_fixture

        for size in ((168, 156), (192, 192), (224, 224)):
            with self.subTest(size=size):
                stream = BytesIO()
                circular_fixture().resize(size, Image.Resampling.LANCZOS).save(stream, "JPEG", quality=95)
                raw = stream.getvalue()
                self.assertIn(b"JFIF", raw[:20])
                file = ("fundus.jfif", raw, "application/octet-stream")
                preview = self.owner.post("/api/screenings/quality", files={"file": file}).json()
                self.assertEqual((preview["width"], preview["height"]), size)
                if min(size) < 160:
                    self.assertFalse(preview["checks"]["file_validation"]["passed"])
                    self.assertIn("168 × 156", preview["checks"]["file_validation"]["reason"])
                    self.assertIsNone(preview["checks"]["fundus_check"]["passed"])
                    self.assertIsNone(preview["checks"]["quality_metrics"]["passed"])
                    self.assertNotIn("enhancement", preview)
                else:
                    self.assertTrue(preview["checks"]["file_validation"]["passed"])
                    self.assertTrue(preview["checks"]["fundus_check"]["passed"])
                    self.assertEqual(bool(preview["resolution_warning"]), min(size) < 224)
                    self.assertEqual(preview["decision"], "good")
                    response = self.owner.post("/api/screenings", files={"file": file},
                                               data={"eye": "left", "consent": "true"})
                    self.assertEqual(response.status_code, 201, response.text)
                    original = self.owner.get(response.json()["image_url"])
                    self.assertEqual(original.headers["content-type"], "image/jpeg")
                    self.assertEqual(original.content, raw)

    def test_512_px_dull_image_reaches_enhancement_and_reports_recheck(self):
        from tests.test_image_quality import circular_fixture

        stream = BytesIO()
        circular_fixture(contrast=8).save(stream, "PNG")
        response = self.owner.post("/api/screenings/quality",
                                   files={"file": ("dull.png", stream.getvalue(), "image/png")})
        self.assertEqual(response.status_code, 200)
        report = response.json()
        self.assertEqual((report["width"], report["height"]), (512, 512))
        comparison = report["enhancement"]
        self.assertTrue(comparison["before"]["checks"]["file_validation"]["passed"])
        self.assertTrue(comparison["before"]["checks"]["fundus_check"]["passed"])
        self.assertFalse(comparison["before"]["checks"]["quality_metrics"]["passed"])
        self.assertEqual(comparison["steps"][0]["name"], "CLAHE")
        self.assertFalse(comparison["after"]["checks"]["quality_metrics"]["passed"])
        self.assertGreater(comparison["after"]["metrics"]["contrast"], comparison["before"]["metrics"]["contrast"])
        self.assertEqual(report["decision"], "rejected_after_enhancement")
        self.assertTrue(report["enhanced_image_url"].startswith("data:image/jpeg;base64,"))

    def test_demo_and_unavailable_are_distinct(self):
        uploaded = upload(self.owner, test_image()).json()
        self.assertFalse(uploaded["demo"])
        self.assertEqual(uploaded["processing_status"], "model_unavailable")
        self.assertIsNone(uploaded["prediction"]["dr"]["grade"])
        self.assertEqual(uploaded["prediction"]["glaucoma"]["state"], "not_assessed")
        demo = self.owner.post("/api/screenings/demo").json()
        self.assertTrue(demo["demo"])
        self.assertEqual(demo["prediction"]["dr"]["probabilities"], [0.04, 0.08, 0.79, 0.07, 0.02])
        self.assertIsNone(demo["prediction"]["heatmap"])
        self.assertEqual(demo, self.owner.post("/api/screenings/demo").json())
        self.assert_pdf(demo["id"], b"NOT A CLINICAL REPORT", b"Grade 2", b"79%")
        with patch("backend.main.DEMO", False):
            self.assertEqual(self.owner.post("/api/screenings/demo").status_code, 404)

    def test_retry_and_uncertain_result(self):
        with patch("backend.main.inference.run", side_effect=RuntimeError):
            failed = upload(self.owner, test_image()).json()
        self.assertEqual(failed["processing_status"], "failed")
        with patch("backend.main.inference.run", return_value=prediction("uncertain", "Unable to assess confidently.")):
            result = self.owner.post("/api/screenings/" + failed["id"] + "/retry").json()
        self.assertEqual(result["processing_status"], "uncertain")
        self.assertIsNone(result["prediction"]["dr"]["grade"])

    def test_cross_site_write_is_rejected(self):
        response = self.owner.patch("/api/me", json={"name": "Changed"}, headers={"Origin": "https://other.test"})
        self.assertEqual(response.status_code, 403)
        self.assertEqual(self.owner.get("/api/me").json()["name"], "Test member")

    def test_gradcam_owner_can_download_artifacts_and_report(self):
        png = test_image()
        result = prediction("assessed", "Experimental CNN result.", [0.1, 0.1, 0.6, 0.1, 0.1])
        result["_gradcam"] = {key: b64encode(png).decode() for key in ("heatmap", "overlay")}
        with patch("backend.main.inference.run", return_value=result):
            row = upload(self.owner, png).json()
        self.assertNotIn("_gradcam", row["prediction"])
        self.assertEqual(register(self.other, "gradcam-other@example.test").status_code, 201)
        for url in row["prediction"]["heatmap"].values():
            self.assertEqual(self.owner.get(url).content, png)
            self.assertEqual(self.other.get(url).status_code, 404)
        report = self.assert_pdf(row["id"], b"CNN Grad-CAM heatmap")
        self.assertRegex(report, rb"/Subtype\s*/Image\b")
        self.assertRegex(report, rb"/FormXob\.[a-f0-9]+ Do")

    def test_models_keep_separate_grades_and_pdf_reports(self):
        cnn = prediction("assessed", "CNN output.", [.01, .01, .9, .04, .04])
        dino = prediction("assessed", "DINOv2 output.", [.01, .01, .04, .04, .9])
        with patch("backend.main.inference.run", return_value=cnn), patch("backend.main.dino_inference") as model:
            model.run.return_value = dino
            row = upload(self.owner, test_image()).json()
            rejected = upload(self.owner, test_image(flat=True)).json()
            model.run.assert_called_once()
        self.assertNotIn("dinov2", rejected["prediction"])
        self.assertEqual(row["prediction"]["dr"]["grade"], 2)
        self.assertEqual(row["prediction"]["dinov2"]["dr"]["grade"], 4)
        self.assert_pdf(row["id"], b"Grade 2", b"CNN")
        with patch("reportlab.rl_config.pageCompression", 0):
            report = self.owner.get(f"/api/screenings/{row['id']}/report?model=dinov2")
        self.assertEqual(report.status_code, 200)
        self.assertIn(b"Grade 4", report.content)
        self.assertNotIn(b"Grade 2", report.content)
        self.assertIn(b"Grad-CAM unavailable", report.content)
        self.assertNotIn(b"/Subtype /Image", report.content)

    def test_efficientnet_artifacts_are_model_specific_and_quality_gated(self):
        png = test_image()
        efficient = prediction("assessed", "EfficientNet-B1 output.", [.01, .01, .04, .9, .04])
        efficient["_gradcam"] = {kind: b64encode(png).decode() for kind in ("heatmap", "overlay")}
        with patch("backend.main.efficientnet_inference") as model:
            model.run.return_value = efficient
            result = upload(self.owner, png).json()
            rejected = upload(self.owner, test_image(flat=True)).json()
            model.run.assert_called_once()
        self.assertNotIn("efficientnet_b1", rejected["prediction"])
        self.assertIsNone(result["prediction"]["dr"]["grade"])
        b1 = result["prediction"]["efficientnet_b1"]
        self.assertEqual(b1["dr"]["grade"], 3)
        self.assertNotIn("_gradcam", b1)
        self.assertEqual(register(self.other, "efficientnet-other@example.test").status_code, 201)
        for url in b1["heatmap"].values():
            self.assertEqual(self.owner.get(url).content, png)
            self.assertEqual(self.other.get(url).status_code, 404)
        base = f"/api/screenings/{result['id']}"
        self.assertEqual(self.owner.get(base + "/gradcam/heatmap").status_code, 404)
        with patch("reportlab.rl_config.pageCompression", 0):
            report = self.owner.get(base + "/report?model=efficientnet_b1")
        self.assertEqual(report.status_code, 200)
        self.assertIn(b"EfficientNet-B1 Grad-CAM heatmap", report.content)
        self.assertIn(b"Grade 3", report.content)

    def assert_pdf(self, identifier, *expected_text):
        with patch("reportlab.rl_config.pageCompression", 0):
            result = self.owner.get(f"/api/screenings/{identifier}/report")
        self.assertEqual(result.status_code, 200, result.text if result.status_code != 200 else "")
        self.assertEqual(result.headers["content-type"], "application/pdf")
        self.assertIn("attachment", result.headers["content-disposition"])
        self.assertTrue(result.content.startswith(b"%PDF-"))
        for phrase in expected_text:
            self.assertIn(phrase, result.content)
        return result.content


def tearDownModule():
    engine.dispose()
    workspace.cleanup()
