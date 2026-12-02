from pathlib import Path
import torch
from torch import nn
from torchvision.models import resnet18, ResNet18_Weights


def build_model(name, num_classes, pretrained=False):
    if name != "resnet18":
        raise ValueError(f"Unsupported model: {name}")
    if pretrained:
        torch.hub.set_dir(str(Path(__file__).resolve().parents[1] / "weights"))
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def load_checkpoint(path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("format_version") != 1 or checkpoint.get("epoch", 0) < 1:
        raise ValueError("Expected a trained checkpoint produced by run_experiment.py train")
    config, classes = checkpoint["config"], checkpoint["classes"]
    model = build_model(config["model"], len(classes), pretrained=False)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    return model.to(device).eval(), checkpoint
