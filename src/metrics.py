from pathlib import Path
from typing import Optional, List, Dict

import numpy as np
import pandas as pd
from skimage.io import imread
from skimage.color import rgb2gray
from skimage.transform import resize
from skimage.metrics import structural_similarity as ssim

from .config import (
    VALUATION_DIR,
    VAL_INPUT_DIR,
    VAL_PHASE1_DIR,
    VAL_PHASE2_DIR,
    VALUATION_STYLES,
    VALUATION_INPUT_NAMES,
    IMAGE_EXTS,
)


def _encontrar_imagem_por_prefixo(pasta: Path, prefixo: str) -> Optional[Path]:

    if not pasta.exists():
        return None

    candidatos: List[Path] = []
    for ext in IMAGE_EXTS:
        candidatos.extend(pasta.glob(f"{prefixo}{ext}"))

    if candidatos:
        return sorted(candidatos)[0]

    for p in pasta.iterdir():
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            if p.stem.startswith(prefixo):
                return p

    return None


def _carregar_em_cinza(path: Path, shape_ref=None) -> np.ndarray:

    img = imread(str(path))

    if img.ndim == 3:
        img = rgb2gray(img)

    img = img.astype("float32")
    img_min, img_max = img.min(), img.max()
    if img_max > img_min:
        img = (img - img_min) / (img_max - img_min)
    else:
        img = np.zeros_like(img, dtype="float32")

    if shape_ref is not None and img.shape != shape_ref:
        img = resize(img, shape_ref, anti_aliasing=True)

    return img


def _ssim_entre(im_ref: Path, im_cmp: Path) -> float:

    try:
        ref = _carregar_em_cinza(im_ref)
        cmp_img = _carregar_em_cinza(im_cmp, shape_ref=ref.shape)
        valor = ssim(ref, cmp_img, data_range=1.0)
        return float(valor)
    except Exception as e:
        print(f"  [AVISO] Falha ao calcular SSIM entre '{im_ref.name}' e '{im_cmp.name}': {e}")
        return float("nan")


def calcular_metricas_fases():
    """
    Estrutura esperada:
      Valuation/
        Entradas/
          cacatua.(jpg|png)
          dino.(...)
          miranha.(...)
        Fase 1/
          cartoon/
            cacatua cartoon 1.(...)
            dino cartoon 1.(...)
            miranha cartoon 1.(...)
          hq/
            ...
          pintura/
            ...
        Fase 2/
          cartoon/
            cacatua cartoon 2.(...)
            ...
          hq/
          pintura/

    """

    print("\n=== Cálculo de métricas entre fases ===\n")

    if not VALUATION_DIR.exists():
        print(f"[ERRO] Pasta 'Valuation' não encontrada em: {VALUATION_DIR}")
        return

    linhas: List[Dict] = []

    for nome_base in VALUATION_INPUT_NAMES:
        entrada_path = None
        for ext in IMAGE_EXTS:
            candidato = VAL_INPUT_DIR / f"{nome_base}{ext}"
            if candidato.exists():
                entrada_path = candidato
                break

        if entrada_path is None:
            print(f"[AVISO] Imagem de entrada '{nome_base}' não encontrada em {VAL_INPUT_DIR}. Pulando.")
            continue

        print(f"Imagem de entrada: {entrada_path.name}")

        for estilo in VALUATION_STYLES:
            prefixo_f1 = f"{nome_base} {estilo} 1"
            prefixo_f2 = f"{nome_base} {estilo} 2"

            pasta_f1 = VAL_PHASE1_DIR / estilo
            pasta_f2 = VAL_PHASE2_DIR / estilo

            img_f1 = _encontrar_imagem_por_prefixo(pasta_f1, prefixo_f1)
            img_f2 = _encontrar_imagem_por_prefixo(pasta_f2, prefixo_f2)

            if img_f1 is None and img_f2 is None:
                print(f"  [AVISO] Nenhuma imagem encontrada para '{nome_base}' no estilo '{estilo}'.")
                continue

            ssim_f1 = float("nan")
            ssim_f2 = float("nan")

            if img_f1 is not None:
                ssim_f1 = _ssim_entre(entrada_path, img_f1)
                print(f"  Fase 1 - Estilo {estilo}: {img_f1.name} -> SSIM = {ssim_f1:.4f}")
            else:
                print(f"  [AVISO] Imagem da Fase 1 não encontrada para '{nome_base}' no estilo '{estilo}'.")

            if img_f2 is not None:
                ssim_f2 = _ssim_entre(entrada_path, img_f2)
                print(f"  Fase 2 - Estilo {estilo}: {img_f2.name} -> SSIM = {ssim_f2:.4f}")
            else:
                print(f"  [AVISO] Imagem da Fase 2 não encontrada para '{nome_base}' no estilo '{estilo}'.")

            linhas.append(
                {
                    "imagem": nome_base,
                    "estilo": estilo,
                    "ssim_fase1": ssim_f1,
                    "ssim_fase2": ssim_f2,
                    "delta_ssim_f2_menos_f1": ssim_f2 - ssim_f1 if not (
                                np.isnan(ssim_f1) or np.isnan(ssim_f2)) else np.nan,
                    "mos_fase1": np.nan,
                    "mos_fase2": np.nan,
                    "delta_mos_f2_menos_f1": np.nan,
                }
            )

    if not linhas:
        print("\n[ERRO] Nenhum par de imagens foi encontrado para cálculo das métricas.")
        return

    df = pd.DataFrame(linhas)

    # Salvar CSV
    csv_path = VALUATION_DIR / "metrics_fases.csv"
    df.to_csv(csv_path, index=False)
    print(f"\n✅ Arquivo de métricas salvo em: {csv_path}\n")

    # Resumo médio por estilo
    resumo = df.groupby("estilo")[["ssim_fase1", "ssim_fase2", "delta_ssim_f2_menos_f1"]].mean()
    print("Médias de SSIM por estilo (Fase 1 x Fase 2):\n")
    print(resumo.to_string(float_format=lambda x: f"{x:.4f}"))

if __name__ == "__main__":
    calcular_metricas_fases()
