"""Tests for UltronForge v0.5.0: OpenAI & Ollama API Server, Measured HF Card, Format Isolation & Global Cleanliness."""

from __future__ import annotations

import ast
from pathlib import Path

from fastapi.testclient import TestClient

from ultronforge.config import ForgeRecipe, ModelSourceSpec, QuantizationConfig
from ultronforge.hub.publisher import generate_hf_model_card
from ultronforge.serve.server import InferenceBackend, create_openai_app


def _make_mock_backend() -> InferenceBackend:
    def _gen(messages, temperature, top_p, max_tokens):
        last = messages[-1]["content"] if messages else ""
        return f"UltronForge echo: {last}", 12, 6

    return InferenceBackend(model_id="ultronforge-test-model", generate_fn=_gen)


def test_openai_and_ollama_api_endpoints_and_streaming() -> None:
    app = create_openai_app(_make_mock_backend())
    client = TestClient(app)

    # Health & OpenAI models
    h = client.get("/health")
    assert h.status_code == 200 and h.json()["status"] == "ok"

    m = client.get("/v1/models")
    assert m.status_code == 200
    assert m.json()["data"][0]["id"] == "ultronforge-test-model"

    # OpenAI Chat Completion (JSON)
    r = client.post(
        "/v1/chat/completions",
        json={"model": "ultronforge-test-model", "messages": [{"role": "user", "content": "Hello world"}]},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["choices"][0]["message"]["content"] == "UltronForge echo: Hello world"
    assert body["usage"]["total_tokens"] == 18

    # OpenAI Chat Completion (SSE streaming)
    rs = client.post(
        "/v1/chat/completions",
        json={"model": "ultronforge-test-model", "messages": [{"role": "user", "content": "Stream test"}], "stream": True},
    )
    assert rs.status_code == 200
    assert "data: [DONE]" in rs.text
    assert "Stream" in rs.text

    # OpenAI Text Completions
    rc = client.post("/v1/completions", json={"prompt": "2+2="})
    assert rc.status_code == 200
    assert "2+2=" in rc.json()["choices"][0]["text"]

    # Ollama-compatible endpoints
    ot = client.get("/api/tags")
    assert ot.status_code == 200
    assert ot.json()["models"][0]["name"] == "ultronforge-test-model"

    oc = client.post("/api/chat", json={"messages": [{"role": "user", "content": "Halo"}]})
    assert oc.status_code == 200
    assert "Halo" in oc.json()["message"]["content"]

    og = client.post("/api/generate", json={"prompt": "Ping"})
    assert og.status_code == 200
    assert "Ping" in og.json()["response"]


def test_openai_api_bearer_key_auth() -> None:
    app = create_openai_app(_make_mock_backend(), api_key="secret-test-key")
    client = TestClient(app)

    assert client.get("/v1/models").status_code == 401
    assert client.get("/v1/models", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert client.get("/v1/models", headers={"Authorization": "Bearer secret-test-key"}).status_code == 200

    # Ollama endpoints must ALSO enforce Bearer auth when --api-key is configured!
    assert client.get("/api/tags").status_code == 401
    assert client.post("/api/chat", json={"messages": [{"role": "user", "content": "Hi"}]}).status_code == 401
    assert client.post("/api/generate", json={"prompt": "Hi"}).status_code == 401
    assert client.get("/api/tags", headers={"Authorization": "Bearer secret-test-key"}).status_code == 200
    assert client.post(
        "/api/chat",
        json={"messages": [{"role": "user", "content": "Hi"}]},
        headers={"Authorization": "Bearer secret-test-key"},
    ).status_code == 200


def test_hf_model_card_shows_measured_artifact_size_and_serve_cmd() -> None:
    rec = ForgeRecipe(
        name="demo_model",
        source=ModelSourceSpec(input="org/demo-model"),
    )
    rec.compress.quantization = QuantizationConfig(target_format="ULTRON_X_SUB10GB")
    card = generate_hf_model_card(
        rec,
        resolved_base_repo="org/demo-model",
        actual_artifact={"format": "ULTRON_X_SUB10GB", "size_gb": 11.84, "compression_ratio": 8.94},
    )
    assert "| Path | Format | Measured Size |" in card
    assert "11.84 GB (8.94x smaller)" in card
    assert "ultronforge serve" in card


def test_global_open_source_cleanliness_and_runner_v05_guards() -> None:
    root = Path(__file__).resolve().parents[1]
    forbidden = ["bamboyid", "colab l4", "nvidia l4", "5tb", "laptop 14", "runs_on_local_14gb", "upload_large_folder"]
    scan_files = (
        list((root / "src").rglob("*.py"))
        + list((root / "src").rglob("*.html"))
        + list((root / "recipes").rglob("*.yaml"))
        + list((root / "notebooks").rglob("*.ipynb"))
        + [root / "README.md"]
    )
    for fp in scan_files:
        text_low = fp.read_text(encoding="utf-8", errors="ignore").lower()
        for phrase in forbidden:
            assert phrase not in text_low, f"Forbidden legacy/personal/hardware phrase '{phrase}' found in {fp}"

    runner_src = (root / "src" / "ultronforge" / "runner.py").read_text(encoding="utf-8")
    ast.parse(runner_src)
    assert 'publish_staging_{target_fmt.lower()}' in runner_src
    assert 'if target_fmt in ("AWQ_INT4", "GPTQ_INT4"):' in runner_src
    assert "actual_artifact=produced_artifact" in runner_src

    stream_src = (root / "src" / "ultronforge" / "compress" / "ultron_x_stream_pt.py").read_text(encoding="utf-8")
    ast.parse(stream_src)
    assert "_spectral_leverage_salience_pt" in stream_src
    assert "adaptive_fidelity_floor" in stream_src
    assert "math.gcd(" in stream_src


def test_commercial_studio_ui_and_svg_brand_assets() -> None:
    from ultronforge.web.app import app as studio_app

    client = TestClient(studio_app)
    r_idx = client.get("/")
    assert r_idx.status_code == 200
    assert "UltronForge Studio" in r_idx.text
    assert "/static/logo.svg" in r_idx.text
    assert "/static/favicon.svg" in r_idx.text

    r_logo = client.get("/static/logo.svg")
    assert r_logo.status_code == 200 and "<svg" in r_logo.text

    r_fav = client.get("/static/favicon.svg")
    assert r_fav.status_code == 200 and "<svg" in r_fav.text

    root = Path(__file__).resolve().parents[1]
    assert (root / "docs" / "assets" / "banner.svg").exists()
    assert (root / "docs" / "assets" / "logo.svg").exists()
    assert (root / ".github" / "workflows" / "ci.yml").exists()

