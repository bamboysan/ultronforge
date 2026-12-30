"""UltronForge: Automated GGUF / FP8 quantization, bit-exact BF16 `.culp v2.2` lossless compression, 9-suite benchmarking, and HF Hub publishing."""

__version__ = "6.0.0"

from ultronforge.config import ForgeRecipe

__all__ = ["ForgeRecipe", "__version__"]
