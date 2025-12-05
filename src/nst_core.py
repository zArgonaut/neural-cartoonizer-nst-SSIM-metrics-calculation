from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models

from .config import NSTConfig, STYLES_DIR, STYLE_CATEGORIES
from .image_io import load_image


class ContentLoss(nn.Module):
    def __init__(self, target: torch.Tensor):
        super().__init__()
        self.target = target.detach()
        self.loss = torch.tensor(0.0)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        self.loss = nn.functional.mse_loss(input, self.target)
        return input


def gram_matrix(input: torch.Tensor) -> torch.Tensor:
    n, c, h, w = input.size()
    features = input.view(n * c, h * w)
    G = torch.mm(features, features.t())
    return G.div(n * c * h * w)


class StyleLoss(nn.Module):
    def __init__(self, target_gram: torch.Tensor):
        super().__init__()
        self.target = target_gram.detach()
        self.loss = torch.tensor(0.0)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        G = gram_matrix(input)
        self.loss = nn.functional.mse_loss(G, self.target)
        return input


class TVLoss(nn.Module):
    def __init__(self, weight: float = 1e-6):
        super().__init__()
        self.weight = weight
        self.loss = torch.tensor(0.0)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        x_diff = input[:, :, :, 1:] - input[:, :, :, :-1]
        y_diff = input[:, :, 1:, :] - input[:, :, :-1, :]
        self.loss = self.weight * (x_diff.abs().mean() + y_diff.abs().mean())
        return input


CONTENT_LAYERS = ["conv4_1"]
STYLE_LAYERS = ["conv1_1", "conv2_1", "conv3_1", "conv4_1", "conv5_1"]


def get_vgg19(device: torch.device) -> nn.Sequential:
    vgg = models.vgg19(weights=models.VGG19_Weights.DEFAULT).features.to(device).eval()
    for param in vgg.parameters():
        param.requires_grad_(False)
    return vgg


def build_model_and_losses(
    vgg: nn.Sequential,
    device: torch.device,
    content_img: torch.Tensor,
    style_targets: Dict[str, torch.Tensor],
    tv_weight: float,
) -> Tuple[nn.Sequential, List[ContentLoss], List[StyleLoss], TVLoss]:

    content_losses: List[ContentLoss] = []
    style_losses: List[StyleLoss] = []

    tv_loss_module = TVLoss(weight=tv_weight)

    model = nn.Sequential().to(device)

    i = 0
    for layer in vgg.children():
        if isinstance(layer, nn.Conv2d):
            i += 1
            name = f"conv{i}_1"
        elif isinstance(layer, nn.ReLU):
            name = f"relu{i}_1"
            layer = nn.ReLU(inplace=False)
        elif isinstance(layer, nn.MaxPool2d):
            name = f"pool{i}_1"
        elif isinstance(layer, nn.BatchNorm2d):
            name = f"bn{i}"
        else:
            name = f"layer_{i}"

        model.add_module(name, layer)

        if name in CONTENT_LAYERS:
            target = model(content_img).detach()
            content_loss = ContentLoss(target)
            model.add_module(f"content_loss_{i}", content_loss)
            content_losses.append(content_loss)

        if name in STYLE_LAYERS:
            target_gram = style_targets[name]
            style_loss = StyleLoss(target_gram)
            model.add_module(f"style_loss_{i}", style_loss)
            style_losses.append(style_loss)

    model.add_module("tv_loss", tv_loss_module)

    return model, content_losses, style_losses, tv_loss_module


def _list_style_images_for_category(category_key: str) -> List[Path]:
    info = STYLE_CATEGORIES[category_key]
    subdir = info["subdir"]
    style_dir = STYLES_DIR / subdir
    if not style_dir.exists():
        raise FileNotFoundError(f"Pasta de estilos não encontrada: {style_dir}")

    images = [p for p in style_dir.iterdir()
              if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]

    if not images:
        raise FileNotFoundError(f"Nenhuma imagem de estilo encontrada em {style_dir}")

    return images


def compute_style_targets_for_category(
    category_key: str,
    vgg: nn.Sequential,
    device: torch.device,
    config: NSTConfig,
) -> Dict[str, torch.Tensor]:
    """
    Para cartoon/hq/manga:
        - carrega todas as style images
        - calcula Gram em cada STYLE_LAYER
        - faz média dos Grams

    Para pintura:
        - escolhe apenas style image aleatória
        - usa os Grams dessa imagem
    """
    info = STYLE_CATEGORIES[category_key]
    mode = info["mode"]

    style_paths = _list_style_images_for_category(category_key)

    if mode == "random":
        chosen_paths = [random.choice(style_paths)]
    else:
        chosen_paths = style_paths

    grams_sum: Dict[str, torch.Tensor] = {}
    count = 0

    for path in chosen_paths:
        style_img = load_image(path, config.img_size, device)
        x = style_img

        gram_per_layer: Dict[str, torch.Tensor] = {}
        i = 0

        for layer in vgg.children():
            if isinstance(layer, nn.Conv2d):
                i += 1
                name = f"conv{i}_1"
            elif isinstance(layer, nn.ReLU):
                name = f"relu{i}_1"
                layer = nn.ReLU(inplace=False)
            elif isinstance(layer, nn.MaxPool2d):
                name = f"pool{i}_1"
            elif isinstance(layer, nn.BatchNorm2d):
                name = f"bn{i}"
            else:
                name = f"layer_{i}"

            x = layer(x)

            if name in STYLE_LAYERS:
                gram_per_layer[name] = gram_matrix(x)

        if not grams_sum:
            grams_sum = {k: v.clone() for k, v in gram_per_layer.items()}
        else:
            for k, v in gram_per_layer.items():
                grams_sum[k] += v

        count += 1

    style_targets = {k: v / count for k, v in grams_sum.items()}
    return style_targets


@dataclass
class NSTResult:
    output_img: torch.Tensor
    final_content_loss: float
    final_style_loss: float


def run_neural_style_transfer(
    content_path: Path,
    category_key: str,
    config: NSTConfig,
) -> NSTResult:
    device = torch.device(config.device if torch.cuda.is_available() else "cpu")

    vgg = get_vgg19(device)

    content_img = load_image(content_path, config.img_size, device)

    style_targets = compute_style_targets_for_category(
        category_key=category_key,
        vgg=vgg,
        device=device,
        config=config,
    )

    generated_img = content_img.clone().requires_grad_(True)

    model, content_losses, style_losses, tv_loss_module = build_model_and_losses(
        vgg=vgg,
        device=device,
        content_img=content_img,
        style_targets=style_targets,
        tv_weight=config.tv_weight,
    )

    optimizer = optim.LBFGS([generated_img])

    print(f"Otimizando {content_path.name} para estilo '{category_key}'...")
    run = [0]

    while run[0] <= config.num_steps:

        def closure():
            with torch.no_grad():
                generated_img.clamp_(0, 1)

            optimizer.zero_grad()
            model(generated_img)

            style_score = (
                sum(sl.loss for sl in style_losses)
                if style_losses
                else torch.tensor(0.0, device=device)
            )
            content_score = (
                sum(cl.loss for cl in content_losses)
                if content_losses
                else torch.tensor(0.0, device=device)
            )
            tv_score = tv_loss_module.loss

            loss = (
                config.style_weight * style_score
                + config.content_weight * content_score
                + tv_score
            )
            loss.backward()

            if run[0] % 50 == 0:
                print(
                    f"step {run[0]}:"
                    f" style={style_score.item():.4f}"
                    f" content={content_score.item():.4f}"
                    f" tv={tv_score.item():.4f}"
                )
            run[0] += 1
            return loss

        optimizer.step(closure)

    with torch.no_grad():
        generated_img.clamp_(0, 1)

    final_style = (
        sum(sl.loss for sl in style_losses).item()
        if style_losses
        else 0.0
    )
    final_content = (
        sum(cl.loss for cl in content_losses).item()
        if content_losses
        else 0.0
    )

    return NSTResult(
        output_img=generated_img.detach(),
        final_content_loss=final_content,
        final_style_loss=final_style,
    )
