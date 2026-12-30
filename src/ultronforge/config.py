"""Declarative UltronForge v2 Recipe Schema — Universal Compression-First (Phase 1) + Merging-Ready (Phase 2)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal, Optional

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

HF_REPO_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")


class ModelSourceSpec(BaseModel):
    """Universal primary source model (HF URL, HF Repo ID, Ollama command/tag, or local path)."""

    input: str = Field(..., description="Hugging Face URL, Repo ID, 'ollama run ...' command/tag, or local path.")
    revision: str = Field("main", description="Repository revision / branch / tag.")
    trust_remote_code: bool = Field(
        False,
        description="Explicit opt-in required for architectures using custom repository Python code.",
    )
    param_billions: Optional[float] = Field(
        None, gt=0.0, description="Optional explicit parameter count (in billions)."
    )


class ModelSpec(BaseModel):
    """Model entry used in multi-model Phase 2 merging / distillation pipelines."""

    id: str = Field(..., description="Hugging Face repo ID or local checkpoint directory.")
    alias: Optional[str] = None
    role: Literal["base", "donor", "teacher", "student"] = "donor"
    weight: float = Field(1.0, ge=0.0, le=5.0)
    density: Optional[float] = Field(None, ge=0.01, le=1.0)
    param_billions: Optional[float] = Field(None, gt=0.0)
    layer_range: Optional[tuple[int, int]] = None
    revision: str = "main"

    @property
    def display_name(self) -> str:
        return self.alias or self.id.split("/")[-1]


class LayerSliceSpec(BaseModel):
    model_id: str
    start_layer: int = Field(..., ge=0)
    end_layer: int = Field(..., gt=0)
    scale: float = Field(1.0, ge=0.0, le=2.0)


class MergeConfig(BaseModel):
    """Phase 2 Multi-model fusion settings (disabled by default in Phase 1 compression recipes)."""

    enabled: bool = False
    method: Literal[
        "linear",
        "slerp",
        "task_arithmetic",
        "ties",
        "dare_ties",
        "della",
        "passthrough",
        "frankenmoe",
        "evolutionary",
    ] = "della"
    density: float = Field(0.55, ge=0.05, le=1.0)
    drop_rate: float = Field(0.25, ge=0.0, le=0.95)
    epsilon: float = Field(0.15, ge=0.0, le=0.45)
    t: float = Field(0.5, ge=0.0, le=1.0)
    lambda_scale: float = Field(1.0, ge=0.1, le=3.0)
    normalize: bool = True
    seed: int = 42
    layer_slices: list[LayerSliceSpec] = Field(default_factory=list)
    moe_num_experts_per_tok: int = Field(2, ge=1, le=8)
    moe_router_prompts: dict[str, list[str]] = Field(default_factory=dict)
    evolutionary_generations: int = Field(10, ge=2, le=100)
    evolutionary_population: int = Field(8, ge=4, le=64)
    evolutionary_size_penalty: float = Field(0.15, ge=0.0, le=2.0)


class ArchitectureTransformConfig(BaseModel):
    """Output architecture selection: preserve native model architecture or apply MoE / MTP transforms."""

    mode: Literal["native", "moefication", "moe_expert_compress"] = Field(
        "native",
        description="'native' preserves exact source architecture; 'moefication' converts dense FFN -> Sparse MoE; 'moe_expert_compress' merges redundant experts in existing MoE models.",
    )
    moefy_num_experts: int = Field(8, ge=2, le=64)
    moefy_active_experts: int = Field(2, ge=1, le=16)
    moe_target_keep_ratio: float = Field(0.75, ge=0.25, le=1.0)
    mtp_mode: Literal["preserve", "attach_draft", "ignore"] = Field(
        "preserve",
        description="'preserve' protects native MTP modules; 'attach_draft' builds separate lossless speculative MTP draft heads; 'ignore' skips MTP.",
    )
    mtp_num_heads: int = Field(2, ge=1, le=6)


class DepthPruningConfig(BaseModel):
    enabled: bool = False
    drop_layers: int = Field(0, ge=0, le=64)
    drop_ratio: float = Field(0.0, ge=0.0, le=0.5)
    protect_first_n: int = Field(2, ge=0, le=16)
    protect_last_n: int = Field(2, ge=0, le=16)
    explicit_drop_indices: list[int] = Field(default_factory=list)


class WeightPruningConfig(BaseModel):
    enabled: bool = False
    method: Literal["wanda", "magnitude", "semi_structured_2_4"] = "wanda"
    sparsity: float = Field(0.25, ge=0.0, le=0.75)
    target_modules: list[str] = Field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    )


class SVDConfig(BaseModel):
    enabled: bool = False
    method: Literal["asvd", "truncated_svd"] = "asvd"
    rank_ratio: float = Field(0.80, ge=0.2, le=0.98)
    min_energy: float = Field(0.95, ge=0.5, le=0.999)
    target_modules: list[str] = Field(default_factory=lambda: ["gate_proj", "up_proj", "down_proj"])


class ParityRecoveryConfig(BaseModel):
    """Pure Original-as-Teacher KL/JSD Self-Distillation strictly to restore fidelity to source weights."""

    enabled: bool = False
    top_k: int = Field(64, ge=8, le=256)
    loss: Literal["reverse_kl", "forward_kl", "jsd"] = "jsd"
    temperature: float = Field(2.0, ge=0.5, le=8.0)
    alpha: float = Field(0.8, ge=0.0, le=1.0)
    lora_r: int = Field(16, ge=4, le=128)
    lora_alpha: int = Field(32, ge=8, le=256)
    steps: int = Field(120, ge=10, le=5000)
    learning_rate: float = Field(1.5e-4, gt=0.0, le=1e-2)
    grad_accum: int = Field(8, ge=1, le=64)
    max_seq_len: int = Field(1024, ge=128, le=8192)


GPU_FORMAT_IDS = {
    "FP8_E4M3", "FP8_E5M2", "AWQ_INT4", "GPTQ_INT4",
    "HQQ_4BIT", "HQQ_3BIT", "HQQ_2BIT", "BNB_INT8", "BNB_NF4",
}
GGUF_FORMAT_IDS = {
    "ULTRON_GGUF_DYNAMIC",
    # Named UltronForge Dynamic GGUF Presets (BPW-normalized, auto-scaled to any model size)
    "UF-IQ2_XXS", "UF-Q2_K_XL", "UF-Q3_K_XL", "UF-IQ4_XS",
    "UF-Q4_K_XL", "UF-Q5_K_XL", "UF-Q6_K_XL", "UF-Q8_K_XL",
    # Standard fixed llama.cpp GGUF presets
    "BF16", "F16", "Q8_0", "Q6_K", "Q5_K_M", "Q5_K_S", "Q4_K_M", "Q4_K_S",
    "IQ4_NL", "IQ4_XS", "Q3_K_M", "Q3_K_S", "IQ3_M", "IQ3_XS", "Q2_K",
    "IQ2_M", "IQ2_XS", "IQ2_XXS", "IQ1_M", "IQ1_S",
}


class QuantizationConfig(BaseModel):
    """Strict 1-Input -> 1-Output high-fidelity target format configuration (architecture always follows source)."""

    enabled: bool = True
    target_format: Optional[str] = Field(
        None,
        description="Single output format (e.g. 'Q4_K_M', 'IQ4_XS', 'FP8_E4M3', 'Q8_0', 'FULL_BF16', 'HQQ_4BIT'). Produces exactly 1 output model matching source architecture.",
    )
    export_full_safetensors: bool = Field(
        False, description="True only when target_format is FULL_BF16/FULL_FP16 (or legacy multi-output)."
    )
    full_dtype: Literal["bfloat16", "float16"] = "bfloat16"
    format: Literal["gguf", "bnb_nf4", "fp8_e4m3", "simulated_int4", "multi", "single", "none"] = "single"
    gpu_quants: list[str] = Field(default_factory=list)
    gguf_quants: list[str] = Field(default_factory=lambda: ["Q4_K_M"])
    use_imatrix: bool = True
    imatrix_mode: Literal["auto", "gpu_only", "cpu", "off"] = Field(
        "auto",
        description=(
            "Controls llama-imatrix calibration: 'auto' tries GPU then falls back to CPU; "
            "'gpu_only' runs GPU imatrix and skips slow pure-CPU fallback (falls back cleanly to imatrix-free knapsack); "
            "'cpu' forces CPU-only imatrix; 'off' skips imatrix."
        ),
    )
    gguf_intermediate_type: Literal["bf16", "f16", "q8_0"] = "q8_0"
    gguf_protect_output_type: str = "Q6_K"
    gguf_protect_embed_type: str = "Q6_K"
    group_size: int = Field(128, ge=32, le=512)
    # ULTRON-GGUF v2 Controls (100% standard .gguf runnable natively in Ollama / LM Studio / llama.cpp!)
    target_size_gb: Optional[float] = Field(
        None, gt=0.0, description="Exact target GGUF size in GB for ULTRON_GGUF_DYNAMIC KL-Knapsack solver."
    )
    target_bpw: Optional[float] = Field(
        None, gt=0.5, le=16.0, description="Optional explicit average bits-per-weight target for ULTRON_GGUF_DYNAMIC."
    )
    enable_fusable_rotation: bool = Field(
        True,
        description="Apply exact offline-fusable global / residual-boundary orthogonal rotation (0% runtime overhead) on equivariant models.",
    )
    enable_intra_vo_mla_rotation: bool = Field(
        True,
        description="Apply strictly orthogonal Intra-MLA Latent (Q_DKV/Q_DQ) & GQA-Safe Intra-Head Value-Output (Q_VO) rotation (0% runtime overhead).",
    )
    enable_swiglu_gauge: bool = Field(
        True,
        description="Apply Zero-Overhead SwiGLU Balanced (alpha=0.5) Scale Equalization + Salience Neuron Permutation before GGUF packing (+6 to +10 dB free!).",
    )
    enable_kl_knapsack: bool = Field(
        True,
        description="Solve per-tensor mixed-precision KL-Knapsack allocation for ULTRON_GGUF_DYNAMIC / targeted GGUF.",
    )
    enable_obc_scale_distill: bool = Field(
        True,
        description="Enable post-quantize Coupled BRECQ + Direct-GGML Cholesky OBC + Exact DCD + Zero-Overhead Scale Self-Distillation in-place GGUF v3 refiner.",
    )
    dcd_sweeps: int = Field(
        2,
        ge=0,
        le=6,
        description="Number of vectorized Exact Discrete Coordinate Descent sweeps inside native ggml blocks.",
    )
    enable_reap_moe_compaction: bool = Field(
        True,
        description="Automatically engage REAP-OMP+ functional MoE expert compaction + Zipfian PLE compaction when a giant MoE checkpoint exceeds target_size_gb below reap_min_bpw_trigger.",
    )
    reap_min_bpw_trigger: float = Field(
        1.85,
        ge=1.0,
        le=4.0,
        description="Minimum MoE BPW before Joint Rate-Distortion REAP-OMP+ compaction activates (0% pruning above this floor!).",
    )
    enable_on_policy_jsd: bool = Field(
        True,
        description="Run Fase 4 HYPERION-JSD-CG (On-Policy Zero-DC Coupled TensorGain + FP32 RMSNorm JSD Distillation) in-place on compiled GGUF (0 extra bytes, 0% runtime overhead!).",
    )
    jsd_steps: int = Field(
        40,
        ge=0,
        le=500,
        description="Optimization steps for Fase 4 HYPERION-JSD-CG on-policy continuous GGUF distillation.",
    )
    direct_gguf_streaming: bool = Field(
        False,
        description="Compile Hugging Face safetensors DIRECTLY into final GGUF v3 layer-by-layer (ZERO intermediate BF16/Q8_0 GGUF file, crash-safe per-layer resume!).",
    )

    @model_validator(mode="after")
    def enforce_single_output_target(self) -> "QuantizationConfig":
        if self.target_format:
            tf = self.target_format.strip().upper()
            if tf == "Q4KM":
                tf = "Q4_K_M"
            elif tf.startswith("UF_") and ("UF-" + tf[3:]) in GGUF_FORMAT_IDS:
                tf = "UF-" + tf[3:]
            self.target_format = tf
            if tf in ("FULL_BF16", "FULL_FP16"):
                self.export_full_safetensors = True
                self.full_dtype = "bfloat16" if tf == "FULL_BF16" else "float16"
                self.gpu_quants = []
                self.gguf_quants = []
                self.format = "single"
            elif tf in GPU_FORMAT_IDS:
                self.export_full_safetensors = False
                self.gpu_quants = [tf]
                self.gguf_quants = []
                self.format = "single"
            elif tf in GGUF_FORMAT_IDS:
                self.export_full_safetensors = False
                self.gpu_quants = []
                self.gguf_quants = [tf]
                self.format = "gguf"
        return self

    def resolved_single_format(self) -> str:
        if self.target_format:
            return self.target_format
        if self.gguf_quants:
            return self.gguf_quants[0].upper()
        if self.gpu_quants:
            return self.gpu_quants[0].upper()
        return f"FULL_{self.full_dtype.upper()}"


class CompressionConfig(BaseModel):
    """Highest-fidelity surgical compression & quantization configuration."""

    tier: Literal["ultra_fidelity", "balanced_parity", "vram_24gb_fit", "max_compression", "custom"] = "balanced_parity"
    rotation_mode: Literal["offline_fusable", "online_quarot_experimental", "none"] = "offline_fusable"
    sensitivity_mixed_precision: bool = True
    kl_quality_gate: float = Field(
        0.03, ge=0.001, le=1.0, description="Max tolerated KL-divergence before structural steps auto-rollback."
    )
    calibration_mode: Literal["sequential_block", "full_model"] = "sequential_block"
    calibration_samples: int = Field(256, ge=16, le=4096)
    custom_calibration_file: Optional[str] = None
    depth_pruning: DepthPruningConfig = Field(default_factory=DepthPruningConfig)
    weight_pruning: WeightPruningConfig = Field(default_factory=WeightPruningConfig)
    svd: SVDConfig = Field(default_factory=SVDConfig)
    parity_recovery: ParityRecoveryConfig = Field(default_factory=ParityRecoveryConfig)
    quantization: QuantizationConfig = Field(default_factory=QuantizationConfig)


class HealDistillConfig(BaseModel):
    """Phase 2 multi-teacher distillation / healing settings (kept for backward compatibility)."""

    self_healing_enabled: bool = False
    lora_r: int = Field(16, ge=4, le=128)
    lora_alpha: int = Field(32, ge=8, le=256)
    lora_dropout: float = Field(0.05, ge=0.0, le=0.3)
    healing_steps: int = Field(150, ge=10, le=5000)
    learning_rate: float = Field(2e-4, gt=0.0, le=1e-2)
    batch_size: int = Field(2, ge=1, le=32)
    grad_accum: int = Field(8, ge=1, le=64)
    max_seq_len: int = Field(1024, ge=128, le=8192)
    multi_teacher_distill_enabled: bool = False
    distill_top_k: int = Field(64, ge=8, le=256)
    distill_temperature: float = Field(2.0, ge=0.5, le=8.0)
    distill_loss: Literal["reverse_kl", "forward_kl", "jsd"] = "jsd"
    distill_alpha: float = Field(0.7, ge=0.0, le=1.0)
    confidence_weighted_fusion: bool = True
    calibration_dataset: str = "HuggingFaceH4/ultrachat_200k"
    calibration_samples: int = Field(256, ge=16, le=10000)


class StorageConfig(BaseModel):
    """Hardware-agnostic 3-tier storage & overflow management."""

    mode: Literal["auto", "local_workspace", "external_mount_spillover", "streaming_shard_by_shard"] = "auto"
    workspace_dir: str = "./runs/workspace"
    external_mount_path: str = "/content/drive/MyDrive/UltronForge_Workspace"
    cleanup_intermediates: bool = True
    resumable: bool = True


class PublishConfig(BaseModel):
    """Direct Hugging Face Hub publishing configuration."""

    push_to_hub: bool = False
    hub_repo_id: Optional[str] = None
    private: bool = False
    generate_model_card: bool = True
    use_large_folder_upload: bool = True
    commit_message: str = "Upload UltronForge high-fidelity compressed model artifacts"

    @field_validator("hub_repo_id")
    @classmethod
    def validate_hub_repo_id(cls, v: Optional[str]) -> Optional[str]:
        if v is None or not v.strip():
            return None
        cleaned = v.strip()
        if cleaned.count("/") != 1 or ":" in cleaned or not HF_REPO_ID_PATTERN.match(cleaned):
            raise ValueError(
                f"Invalid Hugging Face repo ID '{cleaned}'. "
                "Must use exact 'username/repo-name' format (single '/', no ':' or spaces, only letters, numbers, '-', '_', '.')."
            )
        return cleaned


class EvalConfig(BaseModel):
    """Two-tier fidelity parity evaluation: Fast Logit KL/Top-1 Gate + Optional lm-eval."""

    enabled: bool = True
    fast_kl_parity_gate: bool = True
    min_top1_agreement: float = Field(0.92, ge=0.5, le=1.0)
    lm_eval_tasks: list[str] = Field(default_factory=list, description="Optional lm-evaluation-harness tasks (e.g. gsm8k, hellaswag, mmlu).")
    domains: list[str] = Field(
        default_factory=lambda: ["logic", "math", "coding", "indonesian", "general"]
    )
    max_new_tokens: int = Field(128, ge=16, le=1024)
    compute_perplexity: bool = True


class RuntimeConfig(BaseModel):
    """Hardware-agnostic runtime controls."""

    profile: Literal[
        "auto",
        "local",
        "cloud_gpu",
        "distributed_gpu",
        # Legacy aliases accepted transparently
        "colab_l4",
        "colab_t4",
        "colab_a100",
        "local_cpu",
        "multi_gpu",
    ] = "auto"
    dtype: Literal["bfloat16", "float16", "float32"] = "bfloat16"
    streaming_out_of_core: bool = True
    max_shard_size_gb: float = Field(4.5, ge=0.01, le=20.0)
    use_hf_transfer: bool = False
    github_repo: str = Field(
        "bamboysan/ultronforge",
        description="Private/public GitHub repository (`owner/repo`) cloned by GitHub-backed Cloud/Colab runners.",
    )
    github_branch: str = Field("main", description="Git branch for Cloud/Colab runner.")
    output_dir: str = "./runs/ultron_forge_run"
    # Legacy convenience fields synced into `publish` / `storage`
    push_to_hub: bool = False
    hub_repo_id: Optional[str] = None
    save_to_drive: bool = False
    drive_output_path: str = "/content/drive/MyDrive/UltronForge"


class ForgeRecipe(BaseModel):
    """Top-level declarative UltronForge specification."""

    name: str = Field(..., min_length=2, max_length=96)
    description: str = ""
    version: str = "2.0"
    source: Optional[ModelSourceSpec] = None
    models: list[ModelSpec] = Field(default_factory=list)
    architecture_transform: ArchitectureTransformConfig = Field(default_factory=ArchitectureTransformConfig)
    merge: MergeConfig = Field(default_factory=MergeConfig)
    compress: CompressionConfig = Field(default_factory=CompressionConfig)
    heal_distill: HealDistillConfig = Field(default_factory=HealDistillConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    publish: PublishConfig = Field(default_factory=PublishConfig)
    eval: EvalConfig = Field(default_factory=EvalConfig)
    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)

    @model_validator(mode="after")
    def sync_source_and_models(self) -> "ForgeRecipe":
        if self.source is None and not self.models:
            raise ValueError("Recipe must define either `source` (Phase 1 compression) or `models` (Phase 2 merging).")
        if self.source is not None and not self.models:
            self.models = [
                ModelSpec(
                    id=self.source.input,
                    role="base",
                    weight=1.0,
                    param_billions=self.source.param_billions,
                    revision=self.source.revision,
                )
            ]
        elif self.source is None and self.models:
            base = self.get_base_model()
            assert base is not None
            self.source = ModelSourceSpec(
                input=base.id,
                revision=base.revision,
                param_billions=base.param_billions,
            )

        # Sync legacy runtime push/drive flags if set
        if self.runtime.push_to_hub and not self.publish.push_to_hub:
            self.publish.push_to_hub = True
        if self.runtime.hub_repo_id and not self.publish.hub_repo_id:
            self.publish.hub_repo_id = self.runtime.hub_repo_id
        return self

    def get_primary_source(self) -> ModelSourceSpec:
        assert self.source is not None
        return self.source

    def get_base_model(self) -> Optional[ModelSpec]:
        for m in self.models:
            if m.role == "base":
                return m
        return self.models[0] if self.models else None

    def get_donors(self) -> list[ModelSpec]:
        donors = [m for m in self.models if m.role == "donor"]
        if not donors and len(self.models) > 1:
            return self.models[1:]
        return donors

    def get_teachers(self) -> list[ModelSpec]:
        teachers = [m for m in self.models if m.role == "teacher"]
        if not teachers:
            return [m for m in self.models if m.role != "student"]
        return teachers

    def get_student(self) -> Optional[ModelSpec]:
        for m in self.models:
            if m.role == "student":
                return m
        return None

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ForgeRecipe":
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return cls.model_validate(data)

    @classmethod
    def from_yaml_str(cls, text: str) -> "ForgeRecipe":
        data = yaml.safe_load(text)
        return cls.model_validate(data)

    def to_yaml(self) -> str:
        dump = self.model_dump(mode="json", exclude_none=True)
        # Keep clean Phase 1 YAML concise when merge is disabled
        if not self.merge.enabled and len(self.models) == 1 and self.source is not None:
            dump.pop("models", None)
            dump.pop("merge", None)
            dump.pop("heal_distill", None)
        return yaml.safe_dump(dump, sort_keys=False, allow_unicode=True)

    def save_yaml(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(self.to_yaml(), encoding="utf-8")
        return out
