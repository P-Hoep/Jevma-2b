# Jevma-4-E2B-it Architecture Specification

## 1. Backbone: `google/gemma-4-E2B-it`
- **Model Type:** `gemma4` (`Gemma4ForConditionalGeneration`)
- **Config Layout:** Nested `config.text_config` (`hidden_size = 1536`, `num_hidden_layers = 35`)
- **Why bypass `lm_head` and multimodal towers?**
  - Single-pass decision tasks only consume text tokens and never emit autoregressive text tokens.
  - Calling `backbone.model.language_model(input_ids=..., attention_mask=..., use_cache=False)` skips vision/audio encoders and avoids computing the large vocabulary projection matrix, cutting latency and VRAM overhead.

## 2. Pooling Strategy
- Given `attention_mask` of shape `(B, T)`, the index of the last non-padding token for each row is computed as:
  ```python
  positions = torch.arange(T, device=attention_mask.device).unsqueeze(0).expand(B, -1)
  last_idx = (positions * attention_mask.long()).max(dim=1).values
  pooled = hidden[torch.arange(B, device=hidden.device), last_idx, :]
  ```
- This is invariant to left-padding vs. right-padding.

## 3. Calibrated `DecisionHead` (`float32`)
- `LayerNorm(1536)`
- `Linear(1536, 512)` + `GELU` + `Dropout(0.1)`
- `Linear(512, 10)`
- Dynamic logit masking: for each example with `num_choices = N` (`2 <= N <= 10`), logit positions `>= N` are filled with `-1e4` prior to `softmax` / `log_softmax`.
- Weights are serialized separately in `decision_head.safetensors` alongside `decision_head_config.json`.
