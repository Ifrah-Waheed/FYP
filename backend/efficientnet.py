"""EfficientNet-B1 DR preprocessing, inference, and class attribution."""
import torch
from PIL import Image, ImageOps
from torch import nn
from torchvision.models import EfficientNet_B1_Weights, efficientnet_b1

from .cnn import gradcam_images
from .screening import GRADES, prediction

ARCHITECTURE = "retinacare-efficientnet-b1-v1"
IMAGE_SIZE = 240
PRETRAINED = EfficientNet_B1_Weights.IMAGENET1K_V2


def build_model(pretrained=False):
    model = efficientnet_b1(weights=PRETRAINED if pretrained else None)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, len(GRADES))
    return model


def padded_pixels(image):
    oriented = ImageOps.exif_transpose(image).convert("RGB")
    resized = ImageOps.contain(oriented, (IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
    left, top = (IMAGE_SIZE - resized.width) // 2, (IMAGE_SIZE - resized.height) // 2
    canvas = Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE))
    canvas.paste(resized, (left, top))
    pixels = torch.frombuffer(bytearray(canvas.tobytes()), dtype=torch.uint8)
    return pixels.reshape(IMAGE_SIZE, IMAGE_SIZE, 3).permute(2, 0, 1), (left, top, left + resized.width, top + resized.height)


def normalize(pixels):
    values = pixels.float().div_(255)
    return (values - values.new_tensor([.485, .456, .406])[:, None, None]) / values.new_tensor([.229, .224, .225])[:, None, None]


class EfficientNetInference:
    version = ARCHITECTURE

    def __init__(self, checkpoint, minimum_score):
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if (payload.get("architecture"), payload.get("image_size"), payload.get("grades")) != (
            ARCHITECTURE, IMAGE_SIZE, list(GRADES)
        ):
            raise ValueError("Checkpoint architecture, image size, or grade order does not match EfficientNet-B1.")
        self.model = build_model()
        self.model.load_state_dict(payload["weights"])
        self.model.eval().requires_grad_(False)
        self.minimum_score = minimum_score

    def run(self, image, *, explain=True):
        pixels, box = padded_pixels(image)
        with torch.no_grad():
            features = self.model.features(normalize(pixels).unsqueeze(0))
        with torch.set_grad_enabled(explain):
            features.requires_grad_(explain)
            logits = self.model.classifier(self.model.avgpool(features).flatten(1))[0]
            scores = logits.detach().softmax(dim=0)
            if not scores.isfinite().all():
                raise ValueError("EfficientNet-B1 produced invalid scores.")
            score, grade = scores.max(dim=0)
            if score.item() < self.minimum_score:
                return prediction("uncertain", "EfficientNet-B1 did not reach the score threshold.")
            result = prediction("assessed", "Experimental EfficientNet-B1 result. Model scores are uncalibrated.", scores.tolist())
            if explain:
                gradients, = torch.autograd.grad(logits[grade], features)
                activation = (gradients.mean(dim=(2, 3), keepdim=True) * features.detach()).sum(dim=1)[0].relu()
                if artifact := gradcam_images(activation, image, IMAGE_SIZE, box):
                    result["_gradcam"] = artifact
        return result
