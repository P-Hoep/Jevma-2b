#!/usr/bin/env python3
"""Export Jevma-4-E2B-it-L25 (Gemma4TextModel + float32 DecisionHead) to browser-ready ONNX quants (FP16, Q8, Q4 WebGPU)."""

from __future__ import annotations

import argparse
import gc
import json
import logging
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
            externalData: [
              {
                path: 'model.onnx.data',
                data: './model.onnx.data',
              },
            ],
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

    # Silence noisy graph-optimization INFO logs in Colab/terminal output
    for logger_name in ("onnx_ir", "onnxscript", "torch.onnx"):
        logging.getLogger(logger_name).setLevel(logging.WARNING)

    from onnxruntime.quantization import quant_utils
    from onnxruntime.quantization.matmul_nbits_quantizer import (
        DefaultWeightOnlyQuantConfig,
        MatMulNBitsQuantizer,
    )

    out_root = Path(args.out_root)
    # Keep temporary staging on fast local disk (/tmp) rather than slow Google Drive FUSE
    fp16_staging_dir = Path("/tmp/jevmma_onnx_fp16_staging")
    shutil.rmtree(fp16_staging_dir, ignore_errors=True)
    fp16_dir = out_root / "onnx_fp16"
    q8_dir = out_root / "onnx_q8"
    q4_dir = out_root / "onnx_q4_webgpu"
    for d in (out_root, fp16_staging_dir, q4_dir):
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

    # 1. Load PyTorch model in float16 (fits cleanly in 12.7 GB Colab T4 RAM, native for WebGPU Q4F16!)
    print(f"Loading {args.source_model} in float16 for memory-efficient ONNX export...")
    tokenizer = AutoTokenizer.from_pretrained(args.source_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    export_device = "cuda" if torch.cuda.is_available() else "cpu"
    backbone = AutoModel.from_pretrained(
        args.source_model,
        dtype=torch.float16,
        attn_implementation="eager",
        low_cpu_mem_usage=True,
    ).to(export_device).eval()
    head = DecisionHead.from_pretrained(args.source_model, device=export_device).eval()
    wrapper = JevmaOnnxWrapper(backbone, head).eval()

    ref_probs = []
    with torch.no_grad():
        for ctx, choices in test_cases:
            enc = tokenizer(format_decision_prompt(ctx, choices, use_gemma_turns=True), return_tensors="pt")
            logits = wrapper(enc["input_ids"].to(export_device), enc["attention_mask"].to(export_device))[0, : len(choices)]
            ref_probs.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())

    # 2. Export unified FP16 ONNX graph (with float32 DecisionHead!) to fast local /tmp
    fp16_onnx = fp16_staging_dir / "model.onnx"
    print(f"Exporting unified FP16 ONNX graph on {export_device} to {fp16_onnx}...")
    dummy_enc = tokenizer(format_decision_prompt(test_cases[0][0], test_cases[0][1]), return_tensors="pt")
    torch.onnx.export(
        wrapper,
        (dummy_enc["input_ids"].to(export_device), dummy_enc["attention_mask"].to(export_device)),
        str(fp16_onnx),
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_axes={
            "input_ids": {0: "batch_size", 1: "seq_len"},
            "attention_mask": {0: "batch_size", 1: "seq_len"},
            "logits": {0: "batch_size"},
        },
        opset_version=18,
        do_constant_folding=True,
    )
    print(f"Exported base FP16 ONNX ({dir_size_gb(fp16_staging_dir):.2f} GB)")

    del wrapper, backbone, head
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    results = {}
    summary_path = out_root / "browser_quants_summary.json"
    demo_template = Path(__file__).resolve().parent.parent / "hf_bundle" / "demo_browser.html"
    demo_html = demo_template.read_text(encoding="utf-8") if demo_template.exists() else BROWSER_DEMO_HTML

    # 3. Quantize to Q4F16 WebGPU (MatMul + Gather embeddings -> 4-bit, keeping DecisionHead out_proj unquantized!)
    print(f"\n[1/3] Quantizing to Browser WebGPU Q4F16 (MatMul + Gather) -> {q4_dir}...")
    shutil.rmtree(q4_dir, ignore_errors=True)
    q4_dir.mkdir(parents=True, exist_ok=True)
    q4_onnx = q4_dir / "model.onnx"
    q4_config = DefaultWeightOnlyQuantConfig(
        block_size=32,
        is_symmetric=True,
        accuracy_level=4,
        quant_format=quant_utils.QuantFormat.QOperator,
        op_types_to_quantize=("MatMul", "Gather"),
        quant_axes=(("MatMul", 0), ("Gather", 1)),
        bits=4,
    )
    quantizer = MatMulNBitsQuantizer(
        model=str(fp16_onnx),
        bits=4,
        block_size=32,
        is_symmetric=True,
        accuracy_level=4,
        nodes_to_exclude=["out_proj"],
        algo_config=q4_config,
    )
    quantizer.process()
    quantizer.model.save_model_to_file(str(q4_onnx), use_external_data_format=True)
    tokenizer.save_pretrained(q4_dir)
    (q4_dir / "demo_browser.html").write_text(demo_html, encoding="utf-8")
    results["onnx_q4_webgpu"] = benchmark_onnx_model(q4_onnx, tokenizer, test_cases, ref_probs)
    summary_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print("  Q4 WebGPU result:", results["onnx_q4_webgpu"])

    # 4. Quantize to Weight-Only Q8F16 (MatMul + Gather embeddings -> 8-bit, WebGPU + CPU compatible)
    if not args.skip_q8:
        print(f"\n[2/3] Quantizing to Weight-Only Q8F16 (MatMul + Gather) -> {q8_dir}...")
        shutil.rmtree(q8_dir, ignore_errors=True)
        q8_dir.mkdir(parents=True, exist_ok=True)
        q8_onnx = q8_dir / "model.onnx"
        q8_config = DefaultWeightOnlyQuantConfig(
            block_size=32,
            is_symmetric=True,
            accuracy_level=4,
            quant_format=quant_utils.QuantFormat.QOperator,
            op_types_to_quantize=("MatMul", "Gather"),
            quant_axes=(("MatMul", 0), ("Gather", 1)),
            bits=8,
        )
        q8_quantizer = MatMulNBitsQuantizer(
            model=str(fp16_onnx),
            bits=8,
            block_size=32,
            is_symmetric=True,
            accuracy_level=4,
            nodes_to_exclude=["out_proj"],
            algo_config=q8_config,
        )
        q8_quantizer.process()
        q8_quantizer.model.save_model_to_file(str(q8_onnx), use_external_data_format=True)
        tokenizer.save_pretrained(q8_dir)
        (q8_dir / "demo_browser.html").write_text(demo_html, encoding="utf-8")
        results["onnx_q8"] = benchmark_onnx_model(q8_onnx, tokenizer, test_cases, ref_probs)
        summary_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        print("  Q8 result:", results["onnx_q8"])

    # 5. Copy FP16 ONNX directly to Drive (already exported in FP16!)
    if not args.skip_fp16:
        print(f"\n[3/3] Saving FP16 ONNX to {fp16_dir}...")
        shutil.rmtree(fp16_dir, ignore_errors=True)
        shutil.copytree(fp16_staging_dir, fp16_dir)
        tokenizer.save_pretrained(fp16_dir)
        results["onnx_fp16"] = benchmark_onnx_model(fp16_dir / "model.onnx", tokenizer, test_cases, ref_probs)
        summary_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        print("  FP16 result:", results["onnx_fp16"])

    # Clean up temporary local /tmp staging
    shutil.rmtree(fp16_staging_dir, ignore_errors=True)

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
