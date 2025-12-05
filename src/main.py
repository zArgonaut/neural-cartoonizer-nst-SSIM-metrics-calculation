from pathlib import Path
from typing import List

from .config import INPUT_DIR, OUTPUT_DIR, NSTConfig, STYLE_CATEGORIES, get_config_for_category
from .nst_core import run_neural_style_transfer
from .image_io import save_image
from .metrics import calcular_metricas_fases


def listar_imagens_entrada() -> List[Path]:
    """Lista imagens válidas na pasta de entrada."""
    INPUT_DIR.mkdir(parents=True, exist_ok=True)
    imagens = [
        p for p in INPUT_DIR.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    ]
    return sorted(imagens)


def escolher_imagens() -> List[Path]:
    imagens = listar_imagens_entrada()
    if not imagens:
        print(f"\n Nenhuma imagem encontrada em {INPUT_DIR}.")
        return []

    print("\nImagens disponíveis:")
    for idx, img in enumerate(imagens, start=1):
        print(f"{idx}) {img.name}")
    print("0) TODAS")

    escolha = input("Escolha o número da imagem (ou 0 para todas): ").strip()

    if escolha == "0":
        return imagens

    try:
        idx = int(escolha)
    except ValueError:
        print("Entrada inválida, usando TODAS.")
        return imagens

    if 1 <= idx <= len(imagens):
        return [imagens[idx - 1]]

    print("Índice fora do intervalo, usando TODAS.")
    return imagens


def escolher_uma_imagem() -> Path | None:
    imagens = listar_imagens_entrada()
    if not imagens:
        print(f"\n Nenhuma imagem encontrada em {INPUT_DIR}.")
        return None

    print("\nImagens disponíveis:")
    for idx, img in enumerate(imagens, start=1):
        print(f"{idx}) {img.name}")

    escolha = input("Escolha o número da imagem: ").strip()

    try:
        idx = int(escolha)
    except ValueError:
        print("Entrada inválida.")
        return None

    if 1 <= idx <= len(imagens):
        return imagens[idx - 1]

    print("Índice fora do intervalo.")
    return None


def processar_estilo_unico(categoria: str):

    cfg: NSTConfig = get_config_for_category(categoria)
    imagens = escolher_imagens()
    if not imagens:
        return

    for img_path in imagens:
        print(f"\n➡ Processando '{img_path.name}' com estilo '{categoria}'...")
        result = run_neural_style_transfer(
            content_path=img_path,
            category_key=categoria,
            config=cfg,
        )

        out_name = f"{img_path.stem}__nst_{categoria}{img_path.suffix}"
        out_path = OUTPUT_DIR / out_name

        save_image(result.output_img, out_path)

        print(
            f" Salvo: {out_path} "
            f"(content_loss={result.final_content_loss:.4f}, "
            f"style_loss={result.final_style_loss:.4f})"
        )


def processar_todos_os_estilos():

    estilos = ["cartoon", "hq", "manga", "pintura"]

    print("\n=== TODOS OS ESTILOS ===")
    print("1) Escolher UMA imagem e aplicar TODOS os estilos")
    print("2) Usar TODAS as imagens e aplicar TODOS os estilos")
    print("0) Voltar ao menu")
    escolha = input("Opção: ").strip()

    if escolha == "0":
        return

    imagens: List[Path] = []

    if escolha == "1":
        img = escolher_uma_imagem()
        if img is None:
            return
        imagens = [img]
    elif escolha == "2":
        imagens = listar_imagens_entrada()
        if not imagens:
            print(f"\n Nenhuma imagem encontrada em {INPUT_DIR}.")
            return
    else:
        print("Opção inválida.")
        return

    for img_path in imagens:
        print(f"\n Imagem: {img_path.name}")
        for categoria in estilos:
            cfg: NSTConfig = get_config_for_category(categoria)
            print(f"   Aplicando estilo '{categoria}'...")
            result = run_neural_style_transfer(
                content_path=img_path,
                category_key=categoria,
                config=cfg,
            )
            out_name = f"{img_path.stem}__nst_{categoria}{img_path.suffix}"
            out_path = OUTPUT_DIR / out_name
            save_image(result.output_img, out_path)
            print(
                f"     Salvo: {out_path} "
                f"(content_loss={result.final_content_loss:.4f}, "
                f"style_loss={result.final_style_loss:.4f})"
            )


def main():
    print("=== Cartoonizador Neural (NST) ===")

    while True:
        print("\n================ MENU PRINCIPAL =================")
        print("1) Cartoon")
        print("2) HQ")
        print("3) Mangá")
        print("4) Pintura")
        print("5) TODOS os estilos (imagem única ou todas)")
        print("6) Cálculo de métricas entre fases")
        print("0) Sair")
        print("=================================================")

        opcao = input("Opção: ").strip()

        if opcao == "0":
            print("\nEncerrando...")
            break

        if opcao == "1":
            processar_estilo_unico("cartoon")
        elif opcao == "2":
            processar_estilo_unico("hq")
        elif opcao == "3":
            processar_estilo_unico("manga")
        elif opcao == "4":
            processar_estilo_unico("pintura")
        elif opcao == "5":
            processar_todos_os_estilos()
        elif opcao == "6":
            calcular_metricas_fases()
        else:
            print("Opção inválida.")


if __name__ == "__main__":
    main()
