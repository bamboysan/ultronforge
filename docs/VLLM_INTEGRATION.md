# Serving ULTRON-X Models: Native OpenAI/Ollama Server, vLLM Plugin & Instant HTTPS Tunnel

UltronForge v1.0.0 provides three seamless paths for serving compressed **ULTRON-X**, **GGUF**, and **Hugging Face** checkpoints in production or cloud GPU environments.

---

## 1. Native Single-Command OpenAI + Ollama Server (`ultronforge serve`)

Works out-of-the-box for any **ULTRON-X** checkpoint folder, **`.gguf`** file (via `llama-server`), or **Hugging Face Repo ID**:

```bash
# Local OpenAI & Ollama-compatible API on port 8000 (local folder, HF Repo ID, or full HF URL)
ultronforge serve ./publish_staging_ultron_x_hyper --port 8000

# Download & serve ANY Hugging Face model (ULTRON-X, GGUF, or standard HF) -> instant public HTTPS URL
ultronforge serve https://huggingface.co/username/my-ultron-x-model --port 8000 --tunnel

# Protect public endpoints with a Bearer API key
ultronforge serve ./publish_staging_ultron_x_hyper --port 8000 --tunnel --api-key "sk-your-secret-key"
```

### Supported Endpoints
- `POST /v1/chat/completions` (JSON + SSE `stream=true`)
- `POST /v1/completions`
- `GET /v1/models`
- `POST /api/chat` & `POST /api/generate` (Ollama-compatible)
- `GET /api/tags` (Ollama model listing)
- `GET /health`

### Connecting with OpenAI Python SDK

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:8000/v1",  # or https://<tunnel>.trycloudflare.com/v1
    api_key="sk-your-secret-key",
)
resp = client.chat.completions.create(
    model="ultronforge-model",
    messages=[{"role": "user", "content": "Explain Zero-Materialization Factored MoE GEMV."}],
    stream=True,
)
for chunk in resp:
    delta = chunk.choices[0].delta.content
    if delta:
        print(delta, end="", flush=True)
```

---

## 2. Production `vLLM` Quantization Plugin Bridge

UltronForge v1.0.0 ships `ultronforge.serve.vllm_plugin`, which registers the `"ultron_x"` quantization method directly inside `vLLM`'s `QUANTIZATION_METHODS` registry and dispatches decode GEMVs through our **Zero-Materialization Factored MoE** and **Fused Triton Base-3** kernels.

### Programmatic Registration

```python
from ultronforge.serve.vllm_plugin import (
    UltronXQuantConfig,
    get_vllm_launch_command,
    register_ultron_x_vllm_plugin,
)

# Register 'ultron_x' inside vLLM's active registry
status = register_ultron_x_vllm_plugin()
print(status)

# Inspect checkpoint codec metadata
qcfg = UltronXQuantConfig.from_checkpoint("./publish_staging_ultron_x_hyper")
print(qcfg.to_dict())

# Print ready-to-run vLLM OpenAI API launch command
print(get_vllm_launch_command("./publish_staging_ultron_x_hyper", port=8000))
```

---

## 3. Standalone Python Loading with Zipfian Hot-Expert LRU Caching

Every ULTRON-X checkpoint bundles a self-contained `ultron_x_loader.py` (v3.1) so users can load models even without installing UltronForge:

```python
import sys
sys.path.insert(0, "./publish_staging_ultron_x_hyper")

from ultron_x_loader import load_ultron_x_model

# Full VRAM-resident mode (fastest when compressed model fits in VRAM)
model, tokenizer = load_ultron_x_model("./publish_staging_ultron_x_hyper")

# Zipfian Hot-Expert LRU Cache mode (for 200B-600B+ MoE models exceeding single-GPU VRAM):
# Keeps Shared (W_mean, U, V) pinned in GPU VRAM + hot 30% of expert cores in LRU VRAM cache!
model, tokenizer = load_ultron_x_model(
    "./publish_staging_ultron_x_hyper",
    expert_cache_fraction=0.30,
)
```

---

## 4. Live Endpoint & Checkpoint Benchmarking (`ultronforge bench`)

Verify real latency, Perplexity, Logit KL-Divergence vs BF16, and GSM8K accuracy on any running server or local checkpoint:

```bash
# Benchmark a local ULTRON-X checkpoint directly against its BF16 original
ultronforge bench --model ./publish_staging_ultron_x_hyper --reference ./source_checkpoint

# Benchmark any live OpenAI-compatible endpoint (ultronforge serve, vLLM, or llama-server)
ultronforge bench --model http://127.0.0.1:8000
```
