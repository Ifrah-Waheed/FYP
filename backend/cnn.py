"""Shared CNN architecture and preprocessing for training and FastAPI."""
from base64 import b64encode
from io import BytesIO
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torch import nn

from .screening import GRADES, prediction

ARCHITECTURE = "retinacare-cnn-v1"
IMAGE_SIZE = 160


def pixels(image):
    image = ImageOps.exif_transpose(image).convert("RGB")
    image = ImageOps.pad(image, (IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
    return torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8).reshape(
        IMAGE_SIZE, IMAGE_SIZE, 3
    ).permute(2, 0, 1)


class RetinalCNN(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        for inputs, outputs in zip((3, 16, 32, 64), (16, 32, 64, 96)):
            layers.extend([
                nn.Conv2d(inputs, outputs, 3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(outputs),
                nn.ReLU(inplace=True),
            ])
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(nn.AdaptiveAvgPool2d((2, 2)), nn.Flatten(),
                                        nn.Dropout(0.2), nn.Linear(384, len(GRADES)))

    def forward(self, images):
        return self.classifier(self.features(images.float().div(255)))


class CNNInference:
    version = ARCHITECTURE

    def __init__(self, checkpoint: Path, minimum_score: float):
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if (payload.get("architecture"), payload.get("image_size"), payload.get("grades")) != (
            ARCHITECTURE, IMAGE_SIZE, list(GRADES)
        ):
            raise ValueError("Checkpoint architecture, preprocessing, or grade order does not match.")
        self.model = RetinalCNN()
        self.model.load_state_dict(payload["weights"])
        self.model.eval()
        self.minimum_score = minimum_score

    def run(self, image):
        with torch.enable_grad():
            features = self.model.features(pixels(image).unsqueeze(0).float().div(255))
            logits = self.model.classifier(features)[0]
            scores = logits.detach().softmax(dim=0)
            if not scores.isfinite().all():
                raise ValueError("CNN produced invalid scores.")
            score, grade = scores.max(dim=0)
            if score.item() < self.minimum_score:
                return prediction("uncertain", "The CNN did not reach the score threshold.")
            gradients, = torch.autograd.grad(logits[grade], features)
        weights = gradients.mean(dim=(2, 3), keepdim=True)
        activation = (weights * features.detach()).sum(dim=1)[0].relu()
        result = prediction("assessed", "Experimental CNN result. Model scores are uncalibrated.", scores.tolist())
        if artifact := gradcam_images(activation, image):
            result["_gradcam"] = artifact
        return result


def gradcam_images(activation, image, image_size=IMAGE_SIZE, content_box=None):
    # Undo the model input padding before scaling the visible heatmap.
    original_width, original_height = ImageOps.exif_transpose(image).size
    scale = image_size / max(original_width, original_height)
    width, height = max(1, round(original_width * scale)), max(1, round(original_height * scale))
    left, top = round((image_size - width) / 2), round((image_size - height) / 2)
    if not activation.isfinite().all() or activation.max().item() <= 0:
        return None
    intensity = Image.new("F", (activation.shape[1], activation.shape[0]))
    intensity.putdata(activation.flatten().tolist())
    intensity = intensity.resize((image_size, image_size), Image.Resampling.BILINEAR)
    intensity = intensity.crop(content_box or (left, top, left + width, top + height))
    low, high = intensity.getextrema()
    if high <= low:
        return None
    channel = Image.new("L", intensity.size)
    channel.putdata([round(255 * (value - low) / (high - low)) for value in intensity.getdata()])
    display_scale = min(1, 640 / max(original_width, original_height))
    size = (max(1, round(original_width * display_scale)), max(1, round(original_height * display_scale)))
    channel = channel.resize(size, Image.Resampling.BILINEAR)
    heatmap = ImageOps.colorize(channel, "#1e40af", "#df3030", mid="#facc15")
    overlay = heatmap.copy()
    overlay.putalpha(channel)
    result = {}
    for name, artifact in (("heatmap", heatmap), ("overlay", overlay)):
        stream = BytesIO()
        artifact.save(stream, format="PNG")
        result[name] = b64encode(stream.getvalue()).decode("ascii")
    return result
