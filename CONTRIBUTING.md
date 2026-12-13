# Contributing to UltronForge

Thank you for contributing to **UltronForge**! Our mission is to make frontier open-weight LLM compression, mathematical fidelity verification, and low-VRAM serving accessible worldwide.

## Development Setup

```bash
git clone https://github.com/bamboysan/ultronforge.git
cd ultronforge
python -m venv .venv
# Activate virtual environment, then:
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
pytest -v
```

## Engineering Standards

1. **Hardware-Agnostic & Model-Agnostic:** Never hardcode personal accounts, fixed device names, or model-specific preset recipes into core defaults.
2. **Fidelity First:** Any new compression codec or quantization method must include reproducible numerical tests (Cosine Similarity, SQNR, or Logit KL parity) in `tests/`.
3. **Security by Default:** Never log tokens, keep `trust_remote_code=False` opt-in, and never use `shell=True` in Web Studio CLI execution.
4. **Clean Commits & PRs:** Ensure `pytest -v` passes completely before opening a Pull Request.
