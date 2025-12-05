import sys
import torch
import torchvision
from PIL import Image

def main():
    print("============== AMBIENTE PYTHON ==============")
    print("Versão do Python:", sys.version)
    print()

    print("============== PYTORCH =======================")
    print("Torch version:", torch.__version__)
    print("TorchVision version:", torchvision.__version__)
    print("CUDA disponível?:", torch.cuda.is_available())
    print("Device default:", "cuda" if torch.cuda.is_available() else "cpu")
    print()

    print("============== PILLOW ========================")
    print("Versão do Pillow:", Image.__version__)
    print()

    print("============== TESTE DE TENSOR ===============")
    x = torch.rand(3, 3)
    print("Tensor de exemplo:")
    print(x)
    print("Operação OK? Média =", x.mean().item())

    print("\nAmbiente totalmente funcional! 🚀")

if __name__ == "__main__":
    main()
