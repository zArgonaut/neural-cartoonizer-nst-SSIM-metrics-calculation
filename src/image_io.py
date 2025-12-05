from pathlib import Path
from typing import Union

import torch
from PIL import Image
from torchvision import transforms

from .config import INPUT_DIR, OUTPUT_DIR


def load_image(
    path: Union[str, Path],
    img_size: int,
    device: torch.device,
) -> torch.Tensor:

    path = Path(path)
    img = Image.open(path).convert("RGB")

    transform = transforms.Compose([
        transforms.Resize(img_size),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
    ])

    tensor = transform(img).unsqueeze(0).to(device)
    return tensor


def save_image(tensor: torch.Tensor, path: Union[str, Path]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if tensor.dim() == 4 and tensor.size(0) == 1:
        tensor = tensor.squeeze(0)

    tensor = tensor.clamp(0, 1).cpu()

    transforms.ToPILImage()(tensor).save(path)
