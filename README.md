# Neural Cartoonizer – Neural Style Transfer (Phase 2 + Metrics)

This repository implements the **second phase** of an image processing project focused on **artistic style transfer** using **Neural Style Transfer (NST) in PyTorch**, and a **third phase** dedicated to **quantitative and perceptual evaluation** of the results.

The first phase of the work (classical image processing using edge detection and color quantization) is implemented in a separate repository:

> **Phase 1 – Classical Methods (Required for Metrics):**
> [https://github.com/zArgonaut/Deterministic-Art-Style-Image-Converter-Python-TypeScript](https://github.com/zArgonaut/Deterministic-Art-Style-Image-Converter-Python-TypeScript)

The classical implementation is necessary to generate the Phase 1 outputs that are later compared against the neural results in this project.

---

## 1. Project Overview

This project implements a **menu-driven application** that applies Neural Style Transfer (NST) to a small set of input images, using different style categories:

* **Cartoon**
* **HQ (comic book)**
* **Manga**
* **Painting**

The NST pipeline is based on the **Gatys-style method** with:

1.  A pretrained **VGG-19** network as feature extractor.
2.  A combination of **content loss**, **style loss (via Gram matrices)**, and **total variation loss**.
3.  Optimization of the **image pixels themselves** using **L-BFGS**.

In addition to generating stylized images (Phase 2), the repository also includes a **metrics module** that compares:

* **Phase 1 (classical) outputs**
* **Phase 2 (neural NST) outputs**

These are compared against the original input images using **SSIM** and a manually defined **MOS (Mean Opinion Score)** table, simulating human perceptual preference.

---

## 2. Code Structure

The project follows a simple and explicit structure:

```text
project_root/
├── src/
│   ├── main.py
│   ├── config.py
│   ├── image_io.py
│   ├── nst_core.py
│   └── metrics.py              # Valuation/metrics module
│
├── data/
│   ├── inputs/                 # Content images to be stylized
│   ├── outputs/                # NST results (Phase 2)
│   └── styles/
│       ├── cartoon/
│       ├── hq/
│       ├── manga/
│       └── pintura/            # Painting styles (Van Gogh, Monet, etc.)
│
└── Valuation/                  # (or "valuation")
    ├── Entradas/               # Original input images
    ├── Fase 1/                 # Classical results (Phase 1)
    │   ├── cartoon/
    │   ├── hq/
    │   └── pintura/
    └── Fase 2/                 # Neural NST results (Phase 2)
        ├── cartoon/
        ├── hq/
        └── pintura/
```

### 2.1 main.py
Provides a text menu for the user to:
* Apply NST with a single style (Cartoon, HQ, Manga, Painting).
* Apply all styles to a single image or to all images.
* Trigger the metrics calculation between Phase 1 and Phase 2.

It handles interaction by listing available images in `data/inputs` and calling the NST core or metrics module accordingly.

### 2.2 config.py
Centralizes configuration such as base paths and style definitions:

```python
STYLE_CATEGORIES = {
    "cartoon": {"subdir": "cartoon", "mode": "mean"},
    "hq":      {"subdir": "hq",      "mode": "mean"},
    "manga":   {"subdir": "manga",   "mode": "mean"},
    "pintura": {"subdir": "pintura", "mode": "random"},
}
```

It also defines NST hyperparameters through `NSTConfig`:
* `img_size`
* `num_steps`
* `style_weight`, `content_weight`, `tv_weight`
* `device` (e.g., "cuda" or "cpu")

### 2.3 image_io.py
Responsible for loading and saving images:
* `load_image(path, img_size, device)`: Loads RGB, resizes, normalizes to [0, 1], and converts to Tensor.
* `save_image(tensor, path)`: Clamps tensor to [0, 1], converts to PIL, and saves to disk.

### 2.4 nst_core.py
Implements the complete Neural Style Transfer pipeline.

**Key Components:**
* **Loss Modules:** `ContentLoss`, `StyleLoss` (Gram matrices), `TVLoss`.
* **Model:** Loads pretrained VGG-19, freezes parameters, and extracts features.
* **Style Targets (`compute_style_targets_for_category`):**
    * *Cartoon/HQ/Manga:* Averages Gram matrices across all style images (mean style).
    * *Pintura:* Randomly selects one painting style per run.

**Optimization (`run_neural_style_transfer`):**
Optimizes pixels using L-BFGS until convergence and returns an `NSTResult` object.

### 2.5 Metrics module (metrics.py)
Implements the third phase: quantitative comparison.

* Uses **SSIM** (from scikit-image) to compare Original vs. Phase 1 and Original vs. Phase 2.
* Traverses `Valuation/` folders.
* Aggregates results and writes a CSV file (e.g., `metrics_fases.csv`).

---

## 3. Dependency on Phase 1 Repository

The classical pipeline (Phase 1) is not reimplemented here. It is fully available at:
[https://github.com/zArgonaut/Deterministic-Art-Style-Image-Converter-Python-TypeScript](https://github.com/zArgonaut/Deterministic-Art-Style-Image-Converter-Python-TypeScript)

**To obtain consistent metrics:**
1.  Use the **Phase 1 project** to generate stylized images for *cartoon*, *hq*, and *pintura*.
2.  Place Phase 1 outputs in `Valuation/Fase 1/<style>/`.
3.  Use **this Phase 2 project** to generate NST outputs and save them under `Valuation/Fase 2/<style>/`.
4.  Run the metrics option in the menu.

---

## 4. Environment Setup and Installation

The instructions assume a Windows environment (PowerShell), but are adaptable to Linux/macOS.

### 4.1. Check Python Installation
Verify Python version (3.10+ recommended):
```powershell
python --version
```

### 4.2. Clone the Repository
```powershell
git clone https://github.com/zArgonaut/neural-cartoonizer-nst-SSIM-metrics-calculation.git
cd neural-cartoonizer-nst-SSIM-metrics-calculation
```

### 4.3. Create and Activate Virtual Environment
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 4.4. Install Dependencies
If a `requirements.txt` exists:
```powershell
pip install -r requirements.txt
```
Otherwise, install manually:
```powershell
pip install torch torchvision pillow scikit-image
```
* **torch, torchvision:** Neural Style Transfer / VGG-19.
* **pillow:** Image processing.
* **scikit-image:** SSIM and evaluation metrics.

---

## 5. Data and Folder Preparation

Before running, ensure your directory structure is set up:

**Input Images:**
Place content images (e.g., `dino.jpg`) in:
`data/inputs/`

**Style Images:**
Organize style references in:
`data/styles/cartoon/`, `data/styles/hq/`, etc.

**Valuation Structure (For Metrics):**
```text
Valuation/
  Entradas/   (Original input images)
  Fase 1/     (Outputs from classical pipeline)
    cartoon/
    hq/
    pintura/
  Fase 2/     (Outputs from this NST project)
    cartoon/
    hq/
    pintura/
```
*Ensure filenames follow the convention: e.g., `cacatua cartoon 1.png` vs `cacatua cartoon 2.jpg`.*

---

## 6. Running the Application

With the virtual environment activated:

```powershell
python -m src.main
```

**Menu Options:**
1.  **NST Options:** Select style and image(s) to process. Results are saved to `data/outputs/`.
2.  **Metrics Option:** Traverses the Valuation folder, computes SSIM, and saves `metrics_fases.csv`.

---

## 7. Notes and Limitations

* **Performance:** NST is computationally expensive. Processing may take time on CPU.
* **Hyperparameters:** Tuning steps, style weights, and TV regularization significantly impacts visual quality.
* **MOS:** Subjective MOS values in the report are based on manual observation and complement the SSIM analysis.