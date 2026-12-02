#!/usr/bin/env python3
"""Export Jevma-4-E2B-it-L25 (Gemma4TextModel + float32 DecisionHead) to browser-ready ONNX quants (FP16, Q8, Q4 WebGPU)."""

from __future__ import annotations

import argparse
import gc
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer

from jevmma.modeling import DecisionHead
from jevmma.prompting import format_decision_prompt


def dir_size_gb(path: Path) -> float:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / (1024**3)


class JevmaOnnxWrapper(nn.Module):
    """Unified single-pass graph: (input_ids, attention_mask) -> 10 choice logits (float32)."""

    def __init__(self, backbone: nn.Module, head: DecisionHead):
        super().__init__()
        self.backbone = backbone
        self.head = head

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
            return_dict=True,
        )
        hidden = out.last_hidden_state
        # ONNX-friendly last non-padding token index
        seq_len = attention_mask.shape[1]
        positions = torch.arange(seq_len, device=attention_mask.device, dtype=torch.long).unsqueeze(0)
        last_idx = (positions * attention_mask.long()).argmax(dim=1)
        # Gather along dim=1 cleanly for ONNX export
        gather_idx = last_idx.view(-1, 1, 1).expand(-1, 1, hidden.shape[-1])
        pooled = torch.gather(hidden, dim=1, index=gather_idx).squeeze(1)
        return self.head(pooled, num_choices=None)


BROWSER_DEMO_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>Jevma-4-E2B-it-L25 — In-Browser WebGPU Decision Demo</title>
  <script src="https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/ort.webgpu.min.js"></script>
  <style>
    body { font-family: system-ui, sans-serif; max-width: 760px; margin: 2rem auto; padding: 0 1rem; }
    textarea, input { width: 100%; margin: 0.4rem 0 1rem; padding: 0.5rem; font-family: inherit; }
    button { padding: 0.6rem 1.2rem; font-size: 1rem; cursor: pointer; }
    pre { background: #111; color: #0f0; padding: 1rem; overflow-x: auto; border-radius: 6px; }
  </style>
</head>
<body>
  <h1>Jevma-4-E2B-it-L25 (WebGPU ONNX Q4)</h1>
  <p>Serve this folder with <code>python3 -m http.server 8080</code> and open in Chrome/Edge/Safari with WebGPU enabled.</p>
  <label>Context:</label>
  <textarea id="ctx" rows="3">Production database primary replica CPU reached 100% and connection pool is exhausted.</textarea>
  <label>Choices (one per line, 2 to 10):</label>
  <textarea id="choices" rows="4">Trigger immediate automated failover to standby replica
Restart the primary database daemon immediately
Double connection pool limits without scaling compute
Silence alerts and monitor for next 15 minutes</textarea>
  <button id="runBtn">Run Single-Pass Decision</button>
  <pre id="out">Click "Run Single-Pass Decision" to load the WebGPU model...</pre>

  <script type="module">
    import { AutoTokenizer } from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.5.1';

    let session = null;
    let tokenizer = null;
    const out = document.getElementById('out');

    function formatPrompt(context, choices) {
      const keys = 'ABCDEFGHIJ';
      let body = 'Evaluate the context and assign calibrated decision probabilities to each option.\\n\\nContext:\\n'
        + context.trim() + '\\n\\nOptions:\\n';
      choices.forEach((c, i) => { body += `  [${keys[i]}] ${c.trim()}\\n`; });
      body += '\\nDecision:';
      return `<start_of_turn>user\\n${body}<end_of_turn>\\n<start_of_turn>model\\n`;
    }

    function softmax(arr) {
      const m = Math.max(...arr);
      const exps = arr.map(v => Math.exp(v - m));
      const sum = exps.reduce((a, b) => a + b, 0);
      return exps.map(v => v / sum);
    }

    document.getElementById('runBtn').onclick = async () => {
      try {
        if (!tokenizer) {
          out.textContent = 'Loading tokenizer...';
          tokenizer = await AutoTokenizer.from_pretrained('p-hoep/jevma-4-E2B-it-L25');
        }
        if (!session) {
          out.textContent = 'Loading WebGPU ONNX Q4 model (first load may take a moment)...';
          session = await ort.InferenceSession.create('./model.onnx', {
            executionProviders: ['webgpu', 'wasm'],
          });
        }
        const ctx = document.getElementById('ctx').value;
        const choices = document.getElementById('choices').value.split('\\n').map(s => s.trim()).filter(Boolean);
        const prompt = formatPrompt(ctx, choices);
        const enc = await tokenizer(prompt);
        const ids = BigInt64Array.from(Array.from(enc.input_ids.data, x => BigInt(x)));
        const mask = BigInt64Array.from(Array.from(enc.attention_mask.data, x => BigInt(x)));
        const shape = [1, ids.length];

        const t0 = performance.now();
        const feeds = {
          input_ids: new ort.Tensor('int64', ids, shape),
          attention_mask: new ort.Tensor('int64', mask, shape),
        };
        const res = await session.run(feeds);
        const ms = (performance.now() - t0).toFixed(1);

        const logits = Array.from(res.logits.data).slice(0, choices.length);
        const probs = softmax(logits);
        const lines = choices.map((c, i) => `[${(probs[i] * 100).toFixed(2)}%]  ${c}`);
        out.textContent = `Latency: ${ms} ms (WebGPU single-pass)\\n\\n` + lines.join('\\n');
      } catch (err) {
        out.textContent = 'Error: ' + err;
      }
    };
  </script>
</body>
</html>
"""


def benchmark_onnx_model(
    onnx_path: Path,
    tokenizer,
    prompts: list[tuple[str, list[str]]],
    ref_probs: list[np.ndarray],
) -> dict:
    import onnxruntime as ort

    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if "CUDAExecutionProvider" in ort.get_available_providers() else ["CPUExecutionProvider"]
    sess = ort.InferenceSession(str(onnx_path), providers=providers)

    latencies = []
    max_diffs = []
    top1_matches = 0

    for idx, (ctx, choices) in enumerate(prompts):
        prompt = format_decision_prompt(ctx, choices, use_gemma_turns=True)
        enc = tokenizer(prompt, return_tensors="np", truncation=True, max_length=512)
        feeds = {
            "input_ids": enc["input_ids"].astype(np.int64),
            "attention_mask": enc["attention_mask"].astype(np.int64),
        }
        t0 = time.perf_counter()
        logits = sess.run(["logits"], feeds)[0][0, : len(choices)]
        latencies.append((time.perf_counter() - t0) * 1000.0)

        logits = logits - logits.max()
        probs = np.exp(logits) / np.exp(logits).sum()
        diff = float(np.max(np.abs(probs - ref_probs[idx])))
        max_diffs.append(diff)
        if int(np.argmax(probs)) == int(np.argmax(ref_probs[idx])):
            top1_matches += 1

    return {
        "disk_gb": round(dir_size_gb(onnx_path.parent), 3),
        "max_prob_diff": round(max(max_diffs), 5),
        "mean_prob_diff": round(float(np.mean(max_diffs)), 5),
        "top1_parity": round(top1_matches / len(prompts), 4),
        "p50_ms": round(float(np.percentile(latencies, 50)), 2),
        "providers": sess.get_providers(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-model", type=str, default="p-hoep/jevma-4-E2B-it-L25")
    parser.add_argument("--out-root", type=str, default="artifacts/browser_quants_L25")
    parser.add_argument("--skip-q8", action="store_true")
    parser.add_argument("--skip-fp16", action="store_true")
    args = parser.parse_args()

    import onnx
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer

    out_root = Path(args.out_root)
    fp32_dir = out_root / "_staging_fp32"
    fp16_dir = out_root / "onnx_fp16"
    q8_dir = out_root / "onnx_q8"
    q4_dir = out_root / "onnx_q4_webgpu"
    for d in (out_root, fp32_dir, q4_dir):
        d.mkdir(parents=True, exist_ok=True)

    test_cases = [
        (
            "Production database primary replica CPU reached 100% and connection pool is exhausted.",
            [
                "Trigger immediate automated failover to standby replica",
                "Restart the primary database daemon immediately",
                "Double connection pool limits without scaling compute",
                "Silence alerts and monitor for next 15 minutes",
            ],
        ),
        (
            "Policy: refunds require a receipt and purchase within 30 days. Bought 12 days ago, no receipt.",
            ["false", "true"],
        ),
        (
            "API gateway latency spiked from 25ms to 900ms during peak checkout traffic.",
            ["Auto-scale compute nodes and enable caching", "Throttle traffic with HTTP 429", "Ignore latency spike"],
        ),
    ]

    # 1. Load PyTorch model on CPU in float32 for clean ONNX export & reference probabilities
    print(f"Loading {args.source_model} for ONNX export...")
    tokenizer = AutoTokenizer.from_pretrained(args.source_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    backbone = AutoModel.from_pretrained(args.source_model, dtype=torch.float32, attn_implementation="eager", device_map="cpu").eval()
    head = DecisionHead.from_pretrained(args.source_model, device="cpu").eval()
    wrapper = JevmaOnnxWrapper(backbone, head).eval()

    ref_probs = []
    with torch.no_grad():
        for ctx, choices in test_cases:
            enc = tokenizer(format_decision_prompt(ctx, choices, use_gemma_turns=True), return_tensors="pt")
            logits = wrapper(enc["input_ids"], enc["attention_mask"])[0, : len(choices)]
            ref_probs.append(torch.softmax(logits, dim=-1).numpy())

    # 2. Export unified FP32 ONNX graph with external data
    fp32_onnx = fp32_dir / "model.onnx"
    if not fp32_onnx.is_file():
        print(f"Exporting unified ONNX graph to {fp32_onnx} (takes ~1-2 min)...")
        dummy_enc = tokenizer(format_decision_prompt(test_cases[0][0], test_cases[0][1]), return_tensors="pt")
        torch.onnx.export(
            wrapper,
            (dummy_enc["input_ids"], dummy_enc["attention_mask"]),
            str(fp32_onnx),
            input_names=["input_ids", "attention_mask"],
            output_names=["logits"],
            dynamic_axes={
                "input_ids": {0: "batch_size", 1: "seq_len"},
                "attention_mask": {0: "batch_size", 1: "seq_len"},
                "logits": {0: "batch_size"},
            },
            opset_version=17,
            do_constant_folding=True,
        )
        print(f"Exported base ONNX ({dir_size_gb(fp32_dir):.2f} GB)")

    del wrapper, backbone, head
    gc.collect()

    results = {}

    # 3. Quantize to Q4 WebGPU (MatMul + Gather/Embeddings -> 4-bit!)
    print(f"\n[1/3] Quantizing to Browser WebGPU Q4 (MatMul + Gather 4-bit) -> {q4_dir}...")
    q4_onnx = q4_dir / "model.onnx"
    quantizer = MatMulNBitsQuantizer(
        model=str(fp32_onnx),
        bits=4,
        block_size=32,
        is_symmetric=True,
        accuracy_level=4,
        nodes_to_exclude=["out_proj"],  # Keep final DecisionHead linear layer in float32!
    )
    quantizer.process()
    quantizer.model.save_model_to_file(str(q4_onnx), use_external_data_format=True)
    tokenizer.save_pretrained(q4_dir)
    (q4_dir / "demo_browser.html").write_text(BROWSER_DEMO_HTML, encoding="utf-8")
    results["onnx_q4_webgpu"] = benchmark_onnx_model(q4_onnx, tokenizer, test_cases, ref_probs)
    print("  Q4 WebGPU result:", results["onnx_q4_webgpu"])

    # 4. Quantize to INT8 (Q8) for fast CPU / WASM
    if not args.skip_q8:
        print(f"\n[2/3] Quantizing to Dynamic INT8 (Q8) -> {q8_dir}...")
        q8_dir.mkdir(parents=True, exist_ok=True)
        q8_onnx = q8_dir / "model.onnx"
        quantize_dynamic(
            model_input=str(fp32_onnx),
            model_output=str(q8_onnx),
            weight_type=QuantType.QInt8,
            use_external_data_format=True,
        )
        tokenizer.save_pretrained(q8_dir)
        results["onnx_q8"] = benchmark_onnx_model(q8_onnx, tokenizer, test_cases, ref_probs)
        print("  Q8 result:", results["onnx_q8"])

    # 5. Convert to FP16 for high-fidelity WebGPU / CUDA ONNX
    if not args.skip_fp16:
        print(f"\n[3/3] Converting to FP16 ONNX -> {fp16_dir}...")
        try:
            from onnxconverter_common import float16

            fp16_dir.mkdir(parents=True, exist_ok=True)
            fp16_onnx = fp16_dir / "model.onnx"
            m_fp32 = onnx.load(str(fp32_onnx), load_external_data=True)
            m_fp16 = float16.convert_float_to_float16(m_fp32, keep_io_types=True)
            onnx.save_model(
                m_fp16,
                str(fp16_onnx),
                save_as_external_data=True,
                all_tensors_to_one_file=True,
                location="model.onnx.data",
            )
            tokenizer.save_pretrained(fp16_dir)
            results["onnx_fp16"] = benchmark_onnx_model(fp16_onnx, tokenizer, test_cases, ref_probs)
            print("  FP16 result:", results["onnx_fp16"])
        except Exception as exc:
            print(f"  Skipping FP16 conversion ({exc})")

    # Clean up large temporary FP32 staging folder to save Drive space
    shutil.rmtree(fp32_dir, ignore_errors=True)

    summary_path = out_root / "browser_quants_summary.json"
    summary_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    print("\n" + "=" * 86)
    print(f"{'Variant':<18} | {'Disk GB':>8} | {'Top-1 Parity':>12} | {'Max Prob Diff':>13} | {'p50 ms':>10}")
    print("-" * 86)
    for name, r in results.items():
        print(f"{name:<18} | {r['disk_gb']:>8.2f} | {r['top1_parity']*100:>11.1f}% | {r['max_prob_diff']:>13.5f} | {r['p50_ms']:>10.2f}")
    print("=" * 86)
    print(f"\nSaved all browser quants & demo_browser.html to: {out_root}")


if __name__ == "__main__":
    main()
