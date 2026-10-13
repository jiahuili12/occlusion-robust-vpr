"""Inspect this project's runtime without changing global installations."""
import json
import platform
import sys

import torch
import torchvision


if __name__ == "__main__":
    print(json.dumps({
        "python_executable": sys.executable, "python": platform.python_version(),
        "torch": torch.__version__, "torchvision": torchvision.__version__,
        "cuda_available": torch.cuda.is_available(), "cuda_runtime": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }, indent=2))
    if torch.cuda.is_available():
        a = torch.randn(16, 16, device="cuda")
        assert torch.isfinite(a @ a).all()
        print("CUDA operation: PASS")
