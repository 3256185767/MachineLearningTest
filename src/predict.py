from pathlib import Path
import json

from PIL import Image
import torch

from .dataset import build_transform, person_crop_box
from .models import load_checkpoint
from .runtime import select_device, write_json


def predict(args):
    device = select_device(args.allow_cpu)
    model, checkpoint = load_checkpoint(args.checkpoint, device)
    config, classes = checkpoint["config"], checkpoint["classes"]
    with Image.open(args.image) as source:
        image = source.convert("RGB")
    if args.bbox is not None and args.whole_image:
        raise ValueError("Choose --bbox or --whole-image, not both")
    if config["view"] == "person":
        if args.bbox is None and not args.whole_image:
            raise ValueError("Person model requires --bbox xmin ymin xmax ymax (VOC 1-based inclusive), or explicit --whole-image")
        if args.bbox is not None:
            image = image.crop(person_crop_box(args.bbox, *image.size, config["crop_scale"]))
    elif args.bbox is not None:
        raise ValueError("This checkpoint uses full-image input; do not supply a person box")
    tensor = build_transform(config["image_size"])(image).unsqueeze(0).to(device, non_blocking=True)
    with torch.inference_mode(), torch.amp.autocast(device_type=device.type,
            enabled=config["amp_enabled"] and device.type == "cuda"):
        scores = model(tensor).float().sigmoid()[0].cpu().tolist()
    ranked = sorted(zip(classes, scores), key=lambda pair: pair[1], reverse=True)
    result = dict(image=str(Path(args.image).resolve()), checkpoint=str(Path(args.checkpoint).resolve()),
        threshold=config["threshold"], bbox_voc=args.bbox, input_view=config["view"],
        whole_image_override=bool(args.whole_image),
        selected_labels=[c for c, s in ranked if s >= config["threshold"]],
        ranking=[dict(label=c, score=s) for c, s in ranked],
        note="Independent sigmoid scores; not calibrated probabilities. Empty selected_labels is possible.")
    if args.output:
        output = Path(args.output)
        if output.exists():
            raise FileExistsError(f"Prediction output already exists: {output}")
        output.parent.mkdir(parents=True, exist_ok=True)
        write_json(output, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
