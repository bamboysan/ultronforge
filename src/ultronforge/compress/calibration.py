"""Balanced Multi-Domain Calibration Pack for imatrix, Sensitivity Profiling, and KL Parity Recovery."""

from __future__ import annotations

from pathlib import Path

# Diverse multi-domain corpus preventing calibration overfitting to English prose alone:
# Reasoning/CoT, Mathematics, Multi-language Code, JSON/Tool Calling, Technical Prose, and Multilingual/ID.
BALANCED_CALIBRATION_CORPUS: tuple[str, ...] = (
    # 1. Multi-step Reasoning / Chain-of-Thought
    "Problem: A train travels 180 km in 2 hours and 15 minutes, then stops for 30 minutes, then travels 120 km at 80 km/h. Step 1: 2h15m = 2.25h. Step 2: 120/80 = 1.5h. Total elapsed time = 2.25 + 0.5 + 1.5 = 4.25 hours. Average speed across total journey = 300 / 4.25 = 70.59 km/h.",
    "Logic Analysis: If all distributed consensus protocols tolerating Byzantine faults require at least 3f + 1 nodes to survive f faulty replicas, then tolerating f = 4 malicious nodes requires at minimum 13 independent validator nodes.",
    # 2. Mathematics & Linear Algebra
    "Linear Algebra: Let Q be an orthogonal Hadamard matrix satisfying Q^T Q = I. For any activation matrix X and linear projection W, (X Q)(W Q)^T = X (Q Q^T) W^T = X W^T. Rotating activations redistributes extreme channel outliers across all coordinates, reducing uniform quantization MSE without altering full-precision semantics.",
    "Calculus & Probability: Minimize KL(P || Q) = sum_i P(i) log(P(i) / Q(i)). Unlike Forward-KL which spreads probability mass across all modes (mean-seeking), Reverse-KL KL(Q || P) is mode-seeking and prevents compact student models from allocating mass to low-probability hallucinations.",
    # 3. Multi-Language Software Engineering & Algorithms
    "```python\nfrom typing import List\ndef merge_intervals(intervals: List[List[int]]) -> List[List[int]]:\n    intervals.sort(key=lambda x: x[0])\n    merged = []\n    for start, end in intervals:\n        if not merged or start > merged[-1][1]:\n            merged.append([start, end])\n        else:\n            merged[-1][1] = max(merged[-1][1], end)\n    return merged\n```",
    "```rust\npub fn binary_search<T: Ord>(arr: &[T], target: &T) -> Option<usize> {\n    let (mut lo, mut hi) = (0usize, arr.len());\n    while lo < hi {\n        let mid = lo + (hi - lo) / 2;\n        match arr[mid].cmp(target) {\n            std::cmp::Ordering::Equal => return Some(mid),\n            std::cmp::Ordering::Less => lo = mid + 1,\n            std::cmp::Ordering::Greater => hi = mid,\n        }\n    }\n    None\n}\n```",
    "```sql\nWITH ranked_events AS (\n  SELECT user_id, event_ts, revenue,\n         ROW_NUMBER() OVER (PARTITION BY user_id ORDER BY event_ts DESC) AS rn\n  FROM analytics.orders WHERE status = 'completed'\n)\nSELECT user_id, revenue FROM ranked_events WHERE rn = 1;\n```",
    # 4. Structured JSON & Tool-Calling
    '{"tool_call": {"name": "inspect_checkpoint", "arguments": {"repo_id": "Qwen/Qwen3-32B", "formats": ["FP8_E4M3", "Q4_K_M", "IQ4_XS"], "mixed_precision": true, "kl_gate": 0.02}}, "status": "validated"}',
    '{"schema_version": "2.0", "metrics": {"perplexity": 4.82, "kl_divergence": 0.0114, "top1_agreement": 0.968, "compression_ratio": 3.85}}',
    # 5. Bahasa Indonesia Technical, Reasoning & Natural Prose
    "Analisis Sistem: Arsitektur Mixture-of-Experts (MoE) memisahkan lapisan Feed-Forward menjadi banyak jaringan spesialis dengan sebuah router Top-K. Saat memproses satu token, hanya sebagian kecil parameter yang aktif sehingga latensi turun tajam tanpa mengecilkan kapasitas memori pengetahuan model.",
    "Pemecahan Masalah: Diketahui sebuah wadah berisi 40 liter larutan dengan konsentrasi 25%. Jika ditambahkan 10 liter air murni, maka volume zat terlarut tetap 10 liter sedangkan total volume menjadi 50 liter, sehingga konsentrasi akhir adalah 10 / 50 = 20%.",
    # 6. Scientific & Long-Context Technical Synthesis
    "Transformer Memory Hierarchy: During autoregressive decoding, arithmetic intensity is memory-bandwidth bound because each generated token streams all active model weights and KV-cache pages from HBM into SRAM. Reducing active weight bit-width from 16-bit to 4-bit mixed-precision delivers up to 3.5x decoding speedup while preserving attention precision on sensitive value and output projections.",
)


def write_calibration_text_file(output_path: str | Path, *, repeats: int = 8) -> Path:
    """Write a balanced multi-domain calibration corpus suitable for llama-imatrix and activation profiling."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    chunks = list(BALANCED_CALIBRATION_CORPUS) * max(1, repeats)
    out.write_text("\n\n".join(chunks), encoding="utf-8")
    return out
