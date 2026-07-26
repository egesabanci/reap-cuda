"""Opt-in metadata-only compatibility test for a local Qwen3.5/3.6 checkpoint.

Set ``REAP_LOCAL_QWEN35_CHECKPOINT`` to a checkpoint path to run this test. It
uses ``init_empty_weights`` and never reads model tensors, so it validates the
Transformers module layout without allocating the checkpoint's ~67 GiB weights.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest


CHECKPOINT_ENV = "REAP_LOCAL_QWEN35_CHECKPOINT"


def test_qwen35_conditional_checkpoint_metadata_layout():
    checkpoint = os.environ.get(CHECKPOINT_ENV)
    if not checkpoint:
        pytest.skip(f"set {CHECKPOINT_ENV} to run local checkpoint validation")

    checkpoint_path = Path(checkpoint)
    if not checkpoint_path.is_dir():
        pytest.skip(f"local checkpoint not found: {checkpoint_path}")

    from accelerate import init_empty_weights
    from transformers import AutoConfig, AutoModelForImageTextToText, AutoTokenizer

    config = AutoConfig.from_pretrained(checkpoint_path, local_files_only=True)
    assert "Qwen3_5MoeForConditionalGeneration" in (config.architectures or [])
    assert config.text_config.num_hidden_layers == 40
    assert config.text_config.num_experts == 256
    assert config.text_config.num_experts_per_tok == 8

    tokenizer = AutoTokenizer.from_pretrained(checkpoint_path, local_files_only=True)
    assert tokenizer.chat_template

    with init_empty_weights(include_buffers=True):
        model = AutoModelForImageTextToText.from_config(config)

    layers = model.model.language_model.layers
    assert len(layers) == 40
    moe = layers[0].mlp
    assert tuple(moe.experts.gate_up_proj.shape) == (256, 1024, 2048)
    assert tuple(moe.experts.down_proj.shape) == (256, 2048, 512)
    assert tuple(moe.gate.weight.shape) == (256, 2048)

    # Transformers 5.14's conditional wrapper does not instantiate the
    # checkpoint's optional ``mtp.*`` tensors. REAP consequently prunes the
    # loaded text model only; saving this runtime intentionally omits MTP.
    assert not hasattr(model, "mtp")
