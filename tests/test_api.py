import os
import tempfile
import unittest
from base64 import b64encode
from io import BytesIO
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

# Set configuration before importing the application. Each test gets isolated records.
workspace = tempfile.TemporaryDirectory(prefix="retinacare-api-")
os.environ.update(RETINACARE_DATA_DIR=workspace.name, RETINACARE_DEMO="true",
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
    image = Image.new("RGB", (size, size), "black" if flat else (100, 98, 96))
    if not flat:
        draw = ImageDraw.Draw(image)
        for x in range(0, size, 24):
            draw.rectangle((x, 0, x + 10, size), fill=(168, 159, 147))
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
        raw = test_image()
        result = upload(self.owner, raw).json()
        base = "/api/screenings/" + result["id"]
        self.assertEqual(self.owner.get(base + "/image").content, raw)
        self.assertEqual(self.owner.get(base + "/image").headers["content-type"], "image/png")
        self.assertEqual(self.other.get(base + "/image").status_code, 401)
        self.assertEqual(register(self.other, "isolated@example.test").status_code, 201)
        for route in ("", "/image", "/report"):
            self.assertEqual(self.other.get(base + route).status_code, 404)
        self.assertEqual(self.other.post(base + "/retry").status_code, 404)
        self.assertEqual(self.other.get("/api/screenings").json(), [])
        self.assertEqual(self.other.get("/api/admin/users").status_code, 403)
        self.assertEqual(self.other.get(f"/api/admin/screenings/{result['id']}").status_code, 403)
        admin_email = "technical@example.test"
        with Session() as db:
            db.add(User(email=admin_email, name="Technical", password=password_hash(PASSWORD), role="admin"))
            db.commit()
        admin = self.enterContext(TestClient(app))
        self.assertEqual(admin.post("/api/auth/login", json={"email": admin_email, "password": PASSWORD}).status_code, 200)
        operations = admin.get("/api/admin/screenings").json()
        row = next(row for row in operations if row["id"] == result["id"])
        self.assertNotIn("user_id", row)
        self.assertNotIn("image_url", row)
        self.assertNotIn("prediction", row)
        self.assertEqual(admin.get(f"/api/admin/screenings/{result['id']}").json(), row)
        admin_id = admin.get("/api/me").json()["id"]
        self.assertEqual(admin.patch(f"/api/admin/users/{admin_id}", json={"active": False}).status_code, 403)
        self.assertEqual(admin.get(base + "/image").status_code, 403)
        self.assertEqual(admin.get(base + "/report").status_code, 403)
        user_id = self.owner.get("/api/me").json()["id"]
        self.assertEqual(admin.patch(f"/api/admin/users/{user_id}", json={"active": False}).status_code, 200)
        self.assertEqual(self.owner.get(base).status_code, 401)

    def test_validation_and_quality_gate(self):
        self.assertEqual(upload(self.owner, b"invalid").status_code, 422)
        self.assertEqual(upload(self.owner, test_image(size=128)).status_code, 422)
        self.assertEqual(upload(self.owner, test_image(), consent="false").status_code, 422)
        self.assertEqual(upload(self.owner, bytes(10 * 1024 * 1024 + 1)).status_code, 413)
        with patch("backend.main.inference.run") as run_model:
            response = upload(self.owner, test_image(flat=True))
            run_model.assert_not_called()
        self.assertEqual(response.status_code, 201, response.text)
        row = response.json()
        self.assertEqual(row["quality"]["status"], "unsuitable")
        self.assertEqual(row["processing_status"], "rejected")
        self.assertIsNone(row["prediction"]["dr"]["grade"])
        self.assert_pdf(row["id"], b"No disease assessment was performed.")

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
        self.assert_pdf(row["id"], b"Grad-CAM")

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

    def assert_pdf(self, identifier, *expected_text):
        with patch("reportlab.rl_config.pageCompression", 0):
            result = self.owner.get(f"/api/screenings/{identifier}/report")
        self.assertEqual(result.status_code, 200, result.text if result.status_code != 200 else "")
        self.assertEqual(result.headers["content-type"], "application/pdf")
        self.assertIn("attachment", result.headers["content-disposition"])
        self.assertTrue(result.content.startswith(b"%PDF-"))
        for phrase in expected_text:
            self.assertIn(phrase, result.content)


def tearDownModule():
    engine.dispose()
    workspace.cleanup()
