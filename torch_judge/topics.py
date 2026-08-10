"""Learner-facing topic taxonomy for the PyTorch curriculum."""

PYTORCH_TOPICS = {
    "relu": "Tensor operations", "softmax": "Tensor operations", "gelu": "Tensor operations",
    "linear": "Layers", "mlp": "Layers", "conv2d": "Layers", "dropout": "Layers",
    "embedding": "Layers", "weight_init": "Layers",
    "layernorm": "Normalization", "batchnorm": "Normalization", "rmsnorm": "Normalization",
    "attention": "Attention & transformers", "mha": "Attention & transformers",
    "causal_attention": "Attention & transformers", "gqa": "Attention & transformers",
    "sliding_window": "Attention & transformers", "linear_attention": "Attention & transformers",
    "gpt2_block": "Attention & transformers", "kv_cache": "Attention & transformers",
    "cross_attention": "Attention & transformers", "rope": "Attention & transformers",
    "flash_attention": "Attention & transformers",
    "vit_patch": "Model architectures", "moe": "Model architectures",
    "lora": "Model efficiency", "int8_quantization": "Model efficiency",
    "cross_entropy": "Training & optimization", "gradient_clipping": "Training & optimization",
    "adam": "Training & optimization", "cosine_lr": "Training & optimization",
    "gradient_accumulation": "Training & optimization", "linear_regression": "Training & optimization",
    "topk_sampling": "Decoding & tokenization", "beam_search": "Decoding & tokenization",
    "speculative_decoding": "Decoding & tokenization", "bpe": "Decoding & tokenization",
    "dpo_loss": "Preference & RL", "grpo_loss": "Preference & RL",
    "ppo_loss": "Preference & RL", "opd_loss": "Preference & RL",
}


def pytorch_topic(task_id: str) -> str:
    return PYTORCH_TOPICS.get(task_id, "General")


__all__ = ["PYTORCH_TOPICS", "pytorch_topic"]
