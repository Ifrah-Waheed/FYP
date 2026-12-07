"""Frozen DINOv2 ViT-S/14 and a RetinaCare linear classifier."""
import torch
from PIL import Image, ImageOps
from torch import nn
from .config import DATA
from .screening import GRADES, prediction

ARCHITECTURE = "dinov2-vits14-linear"
IMAGE_SIZE = 224
FEATURES = 768


def load_backbone(directory=DATA):
    source = directory / "dinov2-source"
    weights = directory / "dinov2-vits14-backbone.pth"
    if not source.is_dir() or not weights.is_file():
        raise FileNotFoundError("DINOv2 source or backbone weights are missing. See README.md.")
    model = torch.hub.load(str(source), "dinov2_vits14", source="local", pretrained=False)
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    return model.requires_grad_(False).eval()


def pixels(image):
    image = ImageOps.pad(ImageOps.exif_transpose(image).convert("RGB"),
                         (IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BICUBIC)
    tensor = torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8)
    tensor = tensor.reshape(IMAGE_SIZE, IMAGE_SIZE, 3).permute(2, 0, 1).float().div_(255)
    return (tensor - tensor.new_tensor([.485, .456, .406])[:, None, None]) / tensor.new_tensor([.229, .224, .225])[:, None, None]


def embeddings(backbone, batch):
    features = backbone.forward_features(batch)
    return torch.cat((features["x_norm_clstoken"], features["x_norm_patchtokens"].mean(1)), dim=1)


class DinoInference:
    version = ARCHITECTURE

    def __init__(self, checkpoint, minimum_score):
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if (payload.get("architecture"), payload.get("image_size"), payload.get("grades")) != (
            ARCHITECTURE, IMAGE_SIZE, list(GRADES)
        ):
            raise ValueError("DINOv2 checkpoint does not match the configured model.")
        self.head = nn.Linear(FEATURES, len(GRADES))
        self.head.load_state_dict(payload["weights"])
        self.head.eval()
        self.backbone = load_backbone()
        self.minimum_score = minimum_score

    @torch.inference_mode()
    def run(self, image):
        scores = self.head(embeddings(self.backbone, pixels(image).unsqueeze(0)))[0].softmax(0)
        if not scores.isfinite().all():
            raise ValueError("DINOv2 produced invalid scores.")
        if scores.max().item() < self.minimum_score:
            return prediction("uncertain", "DINOv2 did not reach its score threshold.")
        return prediction("assessed", "Experimental DINOv2 result. Model scores are uncalibrated.", scores.tolist())
