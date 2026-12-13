"""UltronForge Universal OpenAI & Ollama-Compatible Serving Engine + vLLM Plugin + Instant HTTPS Tunnel."""

from ultronforge.serve.server import create_openai_app, launch_tunnel_subprocess, serve_model
from ultronforge.serve.vllm_plugin import (
    UltronXLinearMethod,
    UltronXMoEMethod,
    UltronXQuantConfig,
    get_vllm_launch_command,
    is_vllm_available,
    register_ultron_x_vllm_plugin,
)

__all__ = [
    "UltronXLinearMethod",
    "UltronXMoEMethod",
    "UltronXQuantConfig",
    "create_openai_app",
    "get_vllm_launch_command",
    "is_vllm_available",
    "launch_tunnel_subprocess",
    "register_ultron_x_vllm_plugin",
    "serve_model",
]
