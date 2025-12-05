from dataclasses import dataclass
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
INPUT_DIR = DATA_DIR / "inputs"
OUTPUT_DIR = DATA_DIR / "outputs"
STYLES_DIR = DATA_DIR / "styles"
VALUATION_DIR  = BASE_DIR / "valuation"
VAL_INPUT_DIR  = VALUATION_DIR / "entradas"
VAL_PHASE1_DIR = VALUATION_DIR / "fase1"
VAL_PHASE2_DIR = VALUATION_DIR / "fase2"

VALUATION_STYLES = ["cartoon", "hq", "pintura"]

VALUATION_INPUT_NAMES = ["cacatua", "dino", "miranha"]

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


STYLE_CATEGORIES = {
    "cartoon": {
        "subdir": "cartoon",
        "mode": "mean",          # média dos Grams de TODAS as style images
        "display_name": "Cartoon",
    },
    "hq": {
        "subdir": "hq",
        "mode": "mean",
        "display_name": "HQ",
    },
    "manga": {
        "subdir": "manga",
        "mode": "mean",
        "display_name": "Mangá",
    },
    "pintura": {
        "subdir": "pintura",
        "mode": "random",
        "display_name": "Pintura",
    },
}


@dataclass
class NSTConfig:
    img_size: int = 512
    num_steps: int = 300
    style_weight: float = 1e6
    content_weight: float = 1.0
    tv_weight: float = 1e-6
    device: str = "cuda"

def get_config_for_category(category: str) -> NSTConfig:
    if category == "cartoon":
        return NSTConfig(style_weight=2e6, num_steps=150)
    if category == "hq":
        return NSTConfig(style_weight=1_500_000, num_steps=200)
    if category == "manga":
        return NSTConfig(style_weight=8e5, tv_weight=5e-6, num_steps=200)
    if category == "pintura":
        return NSTConfig(style_weight=3e6, num_steps=250)
    return NSTConfig()
