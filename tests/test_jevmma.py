"""Unit tests for Jevma-4-E2B-it core components (no GPU or HF download required)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from jevmma.dataset import deterministic_split, normalize_record
from jevmma.losses import (
    compute_calibration_metrics,
    masked_kl_distillation_loss,
    symmetric_kl_consistency_loss,
)
from jevmma.modeling import (
    DecisionHead,
    DecisionHeadConfig,
    extract_last_token_hidden_state,
    resolve_hidden_size,
    resolve_lora_target_modules,
)
from jevmma.prompting import format_decision_prompt


def test_format_decision_prompt_gemma_turns():
    prompt = format_decision_prompt(
        context="Server CPU at 100%",
        choices=["Scale up", "Ignore"],
        question="Best action?",
        key_style="alpha",
    )
    assert prompt.startswith("<start_of_turn>user\n")
    assert prompt.endswith("<start_of_turn>model\n")
    assert "[A] Scale up" in prompt
    assert "[B] Ignore" in prompt
    assert "Best action?" in prompt


def test_format_decision_prompt_choice_bounds():
    with pytest.raises(ValueError):
        format_decision_prompt("ctx", ["only_one"])
    with pytest.raises(ValueError):
        format_decision_prompt("ctx", [str(i) for i in range(11)])


def test_decision_head_masking_and_roundtrip(tmp_path: Path):
    cfg = DecisionHeadConfig(hidden_size=64, intermediate_size=32, max_choices=10, dropout=0.0)
    head = DecisionHead(cfg).eval()
    x = torch.randn(3, 64, dtype=torch.bfloat16)
    num_choices = torch.tensor([2, 4, 10], dtype=torch.long)

    logits = head(x, num_choices=num_choices)
    assert logits.dtype == torch.float32
    assert logits.shape == (3, 10)
    assert torch.all(logits[0, 2:] == -1e4)
    assert torch.all(logits[1, 4:] == -1e4)

    head.save_pretrained(tmp_path)
    loaded = DecisionHead.from_pretrained(tmp_path, device="cpu").eval()
    logits_loaded = loaded(x, num_choices=num_choices)
    assert torch.allclose(logits, logits_loaded, atol=1e-6)


def test_resolve_hidden_size_gemma4_nested_config():
    gemma4_cfg = SimpleNamespace(model_type="gemma4", text_config=SimpleNamespace(hidden_size=1536))
    assert resolve_hidden_size(gemma4_cfg) == 1536
    flat_cfg = SimpleNamespace(hidden_size=2304)
    assert resolve_hidden_size(flat_cfg) == 2304


def test_extract_last_token_hidden_state_handles_padding():
    class DummyLanguageModel(torch.nn.Module):
        def forward(self, input_ids, attention_mask=None, use_cache=False, return_dict=True):
            # Encode token ID directly into hidden state for exact index verification
            hidden = input_ids.unsqueeze(-1).float().repeat(1, 1, 8)
            return SimpleNamespace(last_hidden_state=hidden)

    class DummyGemma4(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = SimpleNamespace(language_model=DummyLanguageModel())

    backbone = DummyGemma4()
    # Row 0: right-padded (last valid token is 77 at idx 2)
    # Row 1: left-padded (last valid token is 99 at idx 3)
    input_ids = torch.tensor([[10, 20, 77, 0], [0, 11, 22, 99]])
    attention_mask = torch.tensor([[1, 1, 1, 0], [0, 1, 1, 1]])

    pooled = extract_last_token_hidden_state(backbone, input_ids, attention_mask)
    assert pooled.shape == (2, 8)
    assert torch.allclose(pooled[0], torch.full((8,), 77.0))
    assert torch.allclose(pooled[1], torch.full((8,), 99.0))


def test_masked_kl_and_symmetric_consistency_losses():
    # Identical distribution should have near-zero KL loss
    probs = torch.tensor([[0.2, 0.8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    logits = torch.log(probs.clamp_min(1e-7))
    num_choices = torch.tensor([2])

    kl = masked_kl_distillation_loss(logits, probs, num_choices)
    assert kl.item() < 1e-4

    sym = symmetric_kl_consistency_loss(logits, logits.clone(), num_choices)
    assert sym.item() < 1e-5

    metrics = compute_calibration_metrics(logits, probs, num_choices)
    assert metrics["top1_accuracy"] == 1.0
    assert metrics["l1_prob_error"] < 1e-3


def test_normalize_record_and_deterministic_split():
    rec = normalize_record(
        {
            "kind": "choice",
            "state": "Database overloaded",
            "question": "Pick action",
            "options": ["Failover", "Wait"],
            "choice": [0.9, 0.1],
        }
    )
    assert rec is not None
    assert rec["choices"] == ["Failover", "Wait"]
    assert pytest.approx(sum(rec["probs"]), rel=1e-6) == 1.0

    # Binary noul schema
    noul_rec = normalize_record({"state": "Is water wet?", "noul": [0.05, 0.95]})
    assert noul_rec is not None
    assert noul_rec["choices"] == ["false", "true"]

    # Invalid (>10 choices) filtered out
    assert normalize_record({"state": "x", "options": ["a"] * 11, "choice": [1 / 11] * 11}) is None

    # Deterministic split stability
    s1 = deterministic_split("same context")
    s2 = deterministic_split("same context")
    assert s1 == s2 and s1 in {"train", "val", "ood"}


def test_resolve_lora_target_modules_skips_vision_clippable_linear():
    class ClippableLinear(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(8, 8)

    class DummyMultimodal(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.vision_tower = torch.nn.Module()
            self.vision_tower.q_proj = ClippableLinear()
            self.language_model = torch.nn.Module()
            self.language_model.q_proj = torch.nn.Linear(16, 16)
            self.language_model.v_proj = ClippableLinear()

    targets = resolve_lora_target_modules(DummyMultimodal(), ["q_proj", "v_proj"])
    assert targets == ["language_model.q_proj", "language_model.v_proj.linear"]


def test_notebooks_are_valid_json():
    root = Path(__file__).resolve().parents[1]
    for nb in ("notebooks/train_colab.ipynb", "notebooks/train_vastai.ipynb"):
        data = json.loads((root / nb).read_text(encoding="utf-8"))
        assert data["nbformat"] == 4
        assert len(data["cells"]) >= 6
