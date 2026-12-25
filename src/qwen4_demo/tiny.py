"""公開モデルのテキスト部分を小さな次元で初期化する。重みの取得は不要。"""

import torch
from transformers import Qwen4MoeForCausalLM, Qwen4MoeTextConfig


def build_model(vocab_size: int, *, top_k: int = 2, seed: int = 42):
    torch.manual_seed(seed)
    config = Qwen4MoeTextConfig(
        vocab_size=vocab_size,
        hidden_size=32,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        max_position_embeddings=128,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000.0,
            "mrope_section": [3, 3, 2],
        },
        # Gated DeltaNet（第1〜3層）
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        output_gate_type="sigmoid",
        # Qwen Sparse Attention（第4層）
        indexer_n_heads=2,
        indexer_head_dim=16,
        indexer_budget=8,
        indexer_compress_ratio=4,
        # MoE と残差接続
        num_experts=4,
        num_experts_per_tok=top_k,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
        hc_lowrank=8,
        # 第2層の n-gram 埋め込み。既定の表は非常に大きいので必ず縮小する。
        ple_layer_ids=[2],
        heads_per_ngram=2,
        ngram_vocab_size_base=128,
        split_ngram_parts=1,
        eos_token_id=0,
        use_cache=False,
        attn_implementation="eager",
        experts_implementation="eager",
    )
    return Qwen4MoeForCausalLM(config)
