import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader


def select_device(allow_cpu=False):
    if torch.cuda.is_available():
        # Detect runtime/driver failures before launching a training epoch.
        torch.ones(1, device="cuda").add_(1)
        torch.cuda.synchronize()
        return torch.device("cuda")
    if not allow_cpu:
        raise RuntimeError("CUDA unavailable. Fix pytorch/CUDA; --allow-cpu is only for explicit debugging.")
    return torch.device("cpu")


def seed_everything(seed, deterministic=False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cudnn.deterministic = deterministic
    torch.use_deterministic_algorithms(deterministic)


def seed_worker(worker_id):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def make_loader(dataset, batch_size, workers, device, shuffle=False, seed=42):
    if batch_size < 1 or workers < 0:
        raise ValueError("batch_size must be positive and workers nonnegative")
    options = dict(batch_size=batch_size, shuffle=shuffle, num_workers=workers,
                   pin_memory=device.type == "cuda", drop_last=False, worker_init_fn=seed_worker,
                   generator=torch.Generator().manual_seed(seed))
    if workers:
        options.update(persistent_workers=True, prefetch_factor=2)
    return DataLoader(dataset, **options)


def write_json(path, value):
    path = Path(path)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def manifest_hashes(directory, splits):
    directory = Path(directory)
    names = ["class_names.json"] + [f"{s}_manifest.jsonl" for s in splits]
    return {name: file_hash(directory / name) for name in names}


def environment(device):
    import platform
    import torchvision
    return dict(python=platform.python_version(), torch=str(torch.__version__),
                torchvision=str(torchvision.__version__), cuda_build=torch.version.cuda,
                device=str(device), gpu=torch.cuda.get_device_name(0) if device.type == "cuda" else None)
