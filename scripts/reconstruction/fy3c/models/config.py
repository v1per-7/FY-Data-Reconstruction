"""Shared T1 settings for the benchmark and B2 ablations."""


def t1_settings(capacity, days=31):
    return {
        "task_name": "imputation",
        "seq_len": days,
        "pred_len": days,
        "label_len": 0,
        "enc_in": 25,
        "n_heads": capacity,
        "patch_size": 2,
        "patch_stride": 1,
        "n_blocks": [2, 2],
        "downsample_ratio": 2,
        "kernel_size_large": [31, 15],
        "kernel_size_small": 5,
        "imputation_use_mask_embedding": True,
        "ffn_ratio": 1.0,
        "drop_attn": 0.1,
        "drop_path": 0.1,
        "drop_ffn": 0.0,
        "drop_proj": 0.0,
        "drop_head": 0.0,
        "positional_encoding": False,
        "cosine_attention": False,
        "qkv_bias": True,
        "head_params_shared": True,
        "SACA": False,
    }
