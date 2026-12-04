#!/usr/bin/env python3
"""Export Jevma-4-E2B-it-L25 (Gemma4TextModel + float32 DecisionHead) to browser-ready ONNX quants (FP16, Q8, Q4 WebGPU)."""

from __future__ import annotations

import argparse
import gc
import json
import logging
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


def dir_size_gb(path: Path) -> float:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / (1024**3)


def _make_onnx_wrapper(backbone, head, is_equivariant: bool = False):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    if is_equivariant:
        class JevmaV2OnnxWrapper(nn.Module):
            """Unified single-pass L25-v2 graph: (input_ids, attention_mask, opt_end_indices, opt_mask, decision_idx) -> logits (float32)."""

            def __init__(self, b: nn.Module, h: nn.Module):
                super().__init__()
                self.backbone = b
                self.head = h

            def forward(
                self,
                input_ids: torch.Tensor,
                attention_mask: torch.Tensor,
                opt_end_indices: torch.Tensor,
                opt_mask: torch.Tensor,
                decision_idx: torch.Tensor,
            ) -> torch.Tensor:
                out = self.backbone(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    use_cache=False,
                    return_dict=True,
                )
                hidden = out.last_hidden_state  # (B, T, H)
                hdim = hidden.shape[-1]

                # Gather per-option end hidden states (B, K, H) and decision hidden state (B, H)
                opt_gather = opt_end_indices.unsqueeze(-1).expand(-1, -1, hdim)
                opt_hidden = torch.gather(hidden, dim=1, index=opt_gather)
                dec_gather = decision_idx.view(-1, 1, 1).expand(-1, 1, hdim)
                dec_hidden = torch.gather(hidden, dim=1, index=dec_gather).squeeze(1)

                # Explicit float32 forward matching EquivariantOptionHead (pure WebGPU-safe ONNX ops)
                opt_h = self.head.opt_norm(opt_hidden.float())
                dec_h = self.head.dec_norm(dec_hidden.float())
                dec_exp = dec_h.unsqueeze(1).expand(-1, opt_h.shape[1], -1)

                x = F.gelu(self.head.cond_proj(torch.cat([opt_h, dec_exp], dim=-1)))
                d = F.gelu(self.head.dec_proj(dec_h))

                # Explicit multi-head self-attention using trained cross_opt_attn weights
                x_norm = self.head.attn_norm(x)
                attn = self.head.cross_opt_attn
                num_heads = attn.num_heads
                head_dim = attn.embed_dim // num_heads
                bsz = x_norm.shape[0]
                k_len = x_norm.shape[1]

                qkv = F.linear(x_norm, attn.in_proj_weight, attn.in_proj_bias)
                q, k, v = torch.chunk(qkv, 3, dim=-1)
                q = q.view(bsz, k_len, num_heads, head_dim).transpose(1, 2)
                k = k.view(bsz, k_len, num_heads, head_dim).transpose(1, 2)
                v = v.view(bsz, k_len, num_heads, head_dim).transpose(1, 2)

                scores = torch.matmul(q, k.transpose(-2, -1)) * (head_dim ** -0.5)
                key_mask = (~opt_mask).unsqueeze(1).unsqueeze(2)
                scores = scores.masked_fill(key_mask, -1e4)
                attn_probs = torch.softmax(scores, dim=-1)
                ctx = torch.matmul(attn_probs, v).transpose(1, 2).reshape(bsz, k_len, attn.embed_dim)
                attn_out = F.linear(ctx, attn.out_proj.weight, attn.out_proj.bias)

                x = x + attn_out
                x = x + self.head.ffn(self.head.ffn_norm(x))

                d_exp = d.unsqueeze(1).expand(-1, x.shape[1], -1)
                logits = self.head.scorer(torch.cat([d_exp, x], dim=-1)).squeeze(-1)

                if self.head.use_learned_temp:
                    tau = F.softplus(self.head.temp_proj(d)) + self.head.tau_min
                    logits = logits / tau

                return logits.masked_fill(~opt_mask, -1e4)

        return JevmaV2OnnxWrapper(backbone, head).eval()

    class JevmaOnnxWrapper(nn.Module):
        """Unified single-pass graph: (input_ids, attention_mask) -> 10 choice logits (float32)."""

        def __init__(self, b: nn.Module, h: nn.Module):
            super().__init__()
            self.backbone = b
            self.head = h

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
            out = self.backbone(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
                return_dict=True,
            )
            hidden = out.last_hidden_state
            seq_len = attention_mask.shape[1]
            positions = torch.arange(seq_len, device=attention_mask.device, dtype=torch.long).unsqueeze(0)
            last_idx = (positions * attention_mask.long()).argmax(dim=1)
            gather_idx = last_idx.view(-1, 1, 1).expand(-1, 1, hidden.shape[-1])
            pooled = torch.gather(hidden, dim=1, index=gather_idx).squeeze(1)
            return self.head(pooled, num_choices=None)

    return JevmaOnnxWrapper(backbone, head).eval()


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
    pause_token_ids: list[int] | None = None,
) -> dict:
    import onnxruntime as ort
    from jevmma.prompting import encode_with_option_spans, format_decision_prompt

    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if "CUDAExecutionProvider" in ort.get_available_providers() else ["CPUExecutionProvider"]
    sess = ort.InferenceSession(str(onnx_path), providers=providers)
    is_equiv = "opt_end_indices" in {inp.name for inp in sess.get_inputs()}

    latencies = []
    max_diffs = []
    top1_matches = 0

    for idx, (ctx, choices) in enumerate(prompts):
        if is_equiv:
            ids, opt_ends, dec_idx = encode_with_option_spans(
                tokenizer, ctx, choices, max_length=2048, pause_token_ids=pause_token_ids or []
            )
            feeds = {
                "input_ids": np.array([ids], dtype=np.int64),
                "attention_mask": np.ones((1, len(ids)), dtype=np.int64),
                "opt_end_indices": np.array([opt_ends], dtype=np.int64),
                "opt_mask": np.ones((1, len(choices)), dtype=np.bool_),
                "decision_idx": np.array([dec_idx], dtype=np.int64),
            }
            t0 = time.perf_counter()
            logits = sess.run(["logits"], feeds)[0][0]
            latencies.append((time.perf_counter() - t0) * 1000.0)
        else:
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


TEST_CASES = [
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


def _load_summary(summary_path: Path) -> dict:
    if summary_path.exists():
        try:
            return json.loads(summary_path.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def _save_summary(summary_path: Path, results: dict) -> None:
    summary_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


def _find_decision_head_nodes(onnx_path: Path) -> list[str]:
    """Find exact ONNX MatMul/Gemm node names belonging to DecisionHead or EquivariantOptionHead."""
    import onnx

    model = onnx.load(str(onnx_path), load_external_data=False)
    head_tensors: set[str] = set()
    for init in model.graph.initializer:
        if init.name.startswith("head.") or ".head." in init.name:
            head_tensors.add(init.name)
    excluded: set[str] = set()
    for _ in range(6):
        for node in model.graph.node:
            if any(inp in head_tensors for inp in node.input):
                if node.op_type in ("MatMul", "Gemm"):
                    if node.name:
                        excluded.add(node.name)
                else:
                    head_tensors.update(node.output)
    return sorted(excluded)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-model", type=str, default="p-hoep/jevma-4-E2B-it-L25")
    parser.add_argument("--out-root", type=str, default="artifacts/browser_quants_L25")
    parser.add_argument(
        "--export-dtype",
        type=str,
        default="float32",
        choices=["float32", "float16"],
        help="float32 avoids Gemma 4 fp16 activation overflow (recommended on L4/High-RAM).",
    )
    parser.add_argument(
        "--symmetric",
        action="store_true",
        help="Use symmetric 4-bit quantization (default: asymmetric with zero-point, matching MLX).",
    )
    parser.add_argument("--skip-q8", action="store_true")
    parser.add_argument("--skip-fp16", action="store_true")
    parser.add_argument(
        "--stage",
        type=str,
        default="all",
        choices=["all", "export_fp16", "q4_matmul", "q4_gather", "q8", "fp16"],
        help="Run all stages in isolated subprocesses or a single stage.",
    )
    args = parser.parse_args()

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    fp16_staging_dir = Path("/tmp/jevmma_onnx_fp16_staging")
    q4_matmul_dir = Path("/tmp/jevmma_onnx_q4_matmul")
    ref_probs_path = fp16_staging_dir / "ref_probs.json"
    fp16_onnx = fp16_staging_dir / "model.onnx"
    q4_matmul_onnx = q4_matmul_dir / "model.onnx"
    summary_path = out_root / "browser_quants_summary.json"

    # Orchestrator mode: run each heavy stage in its own fresh Python subprocess so OS reclaims 100% RAM!
    if args.stage == "all":
        stages = ["export_fp16", "q4_matmul", "q4_gather"]
        if not args.skip_q8:
            stages.append("q8")
        if not args.skip_fp16:
            stages.append("fp16")
        for st in stages:
            print(f"\n>>> Running isolated stage [{st}] (dtype={args.export_dtype}, symmetric={args.symmetric})...")
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--source-model", args.source_model,
                "--out-root", str(out_root),
                "--export-dtype", args.export_dtype,
                "--stage", st,
            ]
            if args.symmetric:
                cmd.append("--symmetric")
            subprocess.run(cmd, check=True)

        shutil.rmtree(fp16_staging_dir, ignore_errors=True)
        shutil.rmtree(q4_matmul_dir, ignore_errors=True)
        results = _load_summary(summary_path)
        print("\n" + "=" * 86)
        print(f"{'Variant':<18} | {'Disk GB':>8} | {'Top-1 Parity':>12} | {'Max Prob Diff':>13} | {'p50 ms':>10}")
        print("-" * 86)
        for name, r in results.items():
            print(f"{name:<18} | {r['disk_gb']:>8.2f} | {r['top1_parity']*100:>11.1f}% | {r['max_prob_diff']:>13.5f} | {r['p50_ms']:>10.2f}")
        print("=" * 86)
        print(f"\nSaved all browser quants to: {out_root}")
        return

    # Silence noisy graph-optimization INFO logs in Colab/terminal output
    for logger_name in ("onnx_ir", "onnxscript", "torch.onnx"):
        logging.getLogger(logger_name).setLevel(logging.WARNING)

    if args.stage == "export_fp16":
        import torch
        from transformers import AutoModel, AutoTokenizer
        from jevmma.modeling import DecisionHead, EquivariantOptionHead, has_equivariant_head
        from jevmma.prompting import encode_with_option_spans, format_decision_prompt

        tokenizer = AutoTokenizer.from_pretrained(args.source_model)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        shutil.rmtree(fp16_staging_dir, ignore_errors=True)
        fp16_staging_dir.mkdir(parents=True, exist_ok=True)
        torch_dtype = torch.float32 if args.export_dtype == "float32" else torch.float16
        if torch.cuda.is_available():
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            export_device = "cuda" if (args.export_dtype == "float16" or vram_gb >= 18.0) else "cpu"
        else:
            export_device = "cpu"
        is_equiv = has_equivariant_head(args.source_model)
        print(f"Loading {args.source_model} (v2_equivariant={is_equiv}) in {args.export_dtype} on {export_device} for ONNX export...")
        backbone = AutoModel.from_pretrained(
            args.source_model,
            dtype=torch_dtype,
            attn_implementation="eager",
            low_cpu_mem_usage=True,
        ).to(export_device).eval()

        pause_ids: list[int] = []
        if is_equiv:
            head = EquivariantOptionHead.from_pretrained(args.source_model, device=export_device).eval()
            pause_ids = list(head.config.pause_token_ids or [])
            head.config.save(fp16_staging_dir)
        else:
            head = DecisionHead.from_pretrained(args.source_model, device=export_device).eval()

        wrapper = _make_onnx_wrapper(backbone, head, is_equivariant=is_equiv)

        ref_probs = []
        with torch.no_grad():
            for ctx, choices in TEST_CASES:
                if is_equiv:
                    ids, opt_ends, dec_idx = encode_with_option_spans(
                        tokenizer, ctx, choices, max_length=2048, pause_token_ids=pause_ids
                    )
                    logits = wrapper(
                        torch.tensor([ids], dtype=torch.long, device=export_device),
                        torch.ones((1, len(ids)), dtype=torch.long, device=export_device),
                        torch.tensor([opt_ends], dtype=torch.long, device=export_device),
                        torch.ones((1, len(choices)), dtype=torch.bool, device=export_device),
                        torch.tensor([dec_idx], dtype=torch.long, device=export_device),
                    )[0]
                else:
                    enc = tokenizer(format_decision_prompt(ctx, choices, use_gemma_turns=True), return_tensors="pt")
                    logits = wrapper(enc["input_ids"].to(export_device), enc["attention_mask"].to(export_device))[0, : len(choices)]
                ref_probs.append(torch.softmax(logits.float(), dim=-1).cpu().numpy().tolist())
        ref_probs_path.write_text(
            json.dumps({"ref_probs": ref_probs, "is_equivariant": is_equiv, "pause_token_ids": pause_ids}),
            encoding="utf-8",
        )

        print(f"Exporting unified {args.export_dtype.upper()} ONNX graph on {export_device} to {fp16_onnx}...")
        if is_equiv:
            ids, opt_ends, dec_idx = encode_with_option_spans(
                tokenizer, TEST_CASES[0][0], TEST_CASES[0][1], max_length=2048, pause_token_ids=pause_ids
            )
            dummy_inputs = (
                torch.tensor([ids], dtype=torch.long, device=export_device),
                torch.ones((1, len(ids)), dtype=torch.long, device=export_device),
                torch.tensor([opt_ends], dtype=torch.long, device=export_device),
                torch.ones((1, len(TEST_CASES[0][1])), dtype=torch.bool, device=export_device),
                torch.tensor([dec_idx], dtype=torch.long, device=export_device),
            )
            torch.onnx.export(
                wrapper,
                dummy_inputs,
                str(fp16_onnx),
                input_names=["input_ids", "attention_mask", "opt_end_indices", "opt_mask", "decision_idx"],
                output_names=["logits"],
                dynamic_axes={
                    "input_ids": {0: "batch_size", 1: "seq_len"},
                    "attention_mask": {0: "batch_size", 1: "seq_len"},
                    "opt_end_indices": {0: "batch_size", 1: "num_choices"},
                    "opt_mask": {0: "batch_size", 1: "num_choices"},
                    "decision_idx": {0: "batch_size"},
                    "logits": {0: "batch_size", 1: "num_choices"},
                },
                opset_version=18,
                do_constant_folding=True,
            )
        else:
            dummy_enc = tokenizer(format_decision_prompt(TEST_CASES[0][0], TEST_CASES[0][1]), return_tensors="pt")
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
        print(f"Exported base {args.export_dtype.upper()} ONNX ({dir_size_gb(fp16_staging_dir):.2f} GB)")
        return

    ref_meta = json.loads(ref_probs_path.read_text(encoding="utf-8"))
    if isinstance(ref_meta, dict):
        ref_probs = [np.array(p, dtype=np.float32) for p in ref_meta["ref_probs"]]
        pause_token_ids = list(ref_meta.get("pause_token_ids", []))
    else:
        ref_probs = [np.array(p, dtype=np.float32) for p in ref_meta]
        pause_token_ids = []
    eq_cfg_staging = fp16_staging_dir / "equivariant_head_config.json"
    demo_template = Path(__file__).resolve().parent.parent / "hf_bundle" / "demo_browser.html"
    demo_html = demo_template.read_text(encoding="utf-8") if demo_template.exists() else BROWSER_DEMO_HTML
    results = _load_summary(summary_path)

    if args.stage == "q4_matmul":
        from onnxruntime.quantization import quant_utils
        from onnxruntime.quantization.matmul_nbits_quantizer import (
            DefaultWeightOnlyQuantConfig,
            MatMulNBitsQuantizer,
        )

        head_nodes = _find_decision_head_nodes(fp16_onnx)
        print(f"\n[Pass 1/2] Quantizing MatMul layers to 4-bit (is_symmetric={args.symmetric}) -> {q4_matmul_dir}...")
        print(f"  Preserving DecisionHead nodes in float32: {head_nodes}")
        shutil.rmtree(q4_matmul_dir, ignore_errors=True)
        q4_matmul_dir.mkdir(parents=True, exist_ok=True)
        q_config = DefaultWeightOnlyQuantConfig(
            block_size=32,
            is_symmetric=args.symmetric,
            accuracy_level=4,
            quant_format=quant_utils.QuantFormat.QOperator,
            op_types_to_quantize=("MatMul",),
            quant_axes=(("MatMul", 0),),
            bits=4,
        )
        quantizer = MatMulNBitsQuantizer(
            model=str(fp16_onnx),
            bits=4,
            block_size=32,
            is_symmetric=args.symmetric,
            accuracy_level=4,
            nodes_to_exclude=head_nodes,
            algo_config=q_config,
        )
        quantizer.process()
        quantizer.model.save_model_to_file(str(q4_matmul_onnx), use_external_data_format=True)
        print(f"Saved intermediate 4-bit MatMul model ({dir_size_gb(q4_matmul_dir):.2f} GB)")
        return

    if args.stage == "q4_gather":
        from onnxruntime.quantization import quant_utils
        from onnxruntime.quantization.matmul_nbits_quantizer import (
            DefaultWeightOnlyQuantConfig,
            MatMulNBitsQuantizer,
        )

        target_dir = out_root / "onnx_q4_webgpu"
        print(f"\n[Pass 2/2] Quantizing Gather embeddings to 4-bit (is_symmetric={args.symmetric}) -> {target_dir}...")
        shutil.rmtree(target_dir, ignore_errors=True)
        target_dir.mkdir(parents=True, exist_ok=True)
        target_onnx = target_dir / "model.onnx"

        q_config = DefaultWeightOnlyQuantConfig(
            block_size=32,
            is_symmetric=args.symmetric,
            accuracy_level=4,
            quant_format=quant_utils.QuantFormat.QOperator,
            op_types_to_quantize=("Gather",),
            quant_axes=(("Gather", 1),),
            bits=4,
        )
        quantizer = MatMulNBitsQuantizer(
            model=str(q4_matmul_onnx),
            bits=4,
            block_size=32,
            is_symmetric=args.symmetric,
            accuracy_level=4,
            algo_config=q_config,
        )
        quantizer.process()
        quantizer.model.save_model_to_file(str(target_onnx), use_external_data_format=True)
        del quantizer
        gc.collect()
        shutil.rmtree(q4_matmul_dir, ignore_errors=True)

        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.source_model)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.save_pretrained(target_dir)
        if eq_cfg_staging.is_file():
            shutil.copy2(eq_cfg_staging, target_dir / "equivariant_head_config.json")
        (target_dir / "demo_browser.html").write_text(demo_html, encoding="utf-8")
        results["onnx_q4_webgpu"] = benchmark_onnx_model(
            target_onnx, tokenizer, TEST_CASES, ref_probs, pause_token_ids=pause_token_ids
        )
        _save_summary(summary_path, results)
        print("  onnx_q4_webgpu result:", results["onnx_q4_webgpu"])
        return

    if args.stage == "q8":
        from onnxruntime.quantization import quant_utils
        from onnxruntime.quantization.matmul_nbits_quantizer import (
            DefaultWeightOnlyQuantConfig,
            MatMulNBitsQuantizer,
        )

        target_dir = out_root / "onnx_q8"
        print(f"\nQuantizing to onnx_q8 (8-bit MatMul) -> {target_dir}...")
        shutil.rmtree(target_dir, ignore_errors=True)
        target_dir.mkdir(parents=True, exist_ok=True)
        target_onnx = target_dir / "model.onnx"

        q_config = DefaultWeightOnlyQuantConfig(
            block_size=32,
            is_symmetric=True,
            accuracy_level=4,
            quant_format=quant_utils.QuantFormat.QOperator,
            op_types_to_quantize=("MatMul",),
            quant_axes=(("MatMul", 0),),
            bits=8,
        )
        quantizer = MatMulNBitsQuantizer(
            model=str(fp16_onnx),
            bits=8,
            block_size=32,
            is_symmetric=True,
            accuracy_level=4,
            nodes_to_exclude=["out_proj"],
            algo_config=q_config,
        )
        quantizer.process()
        quantizer.model.save_model_to_file(str(target_onnx), use_external_data_format=True)
        del quantizer
        gc.collect()

        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.source_model)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.save_pretrained(target_dir)
        if eq_cfg_staging.is_file():
            shutil.copy2(eq_cfg_staging, target_dir / "equivariant_head_config.json")
        (target_dir / "demo_browser.html").write_text(demo_html, encoding="utf-8")
        results["onnx_q8"] = benchmark_onnx_model(
            target_onnx, tokenizer, TEST_CASES, ref_probs, pause_token_ids=pause_token_ids
        )
        _save_summary(summary_path, results)
        print("  onnx_q8 result:", results["onnx_q8"])
        return

    if args.stage == "fp16":
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.source_model)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        fp16_dir = out_root / "onnx_fp16"
        print(f"\nSaving FP16 ONNX to {fp16_dir}...")
        shutil.rmtree(fp16_dir, ignore_errors=True)
        fp16_dir.mkdir(parents=True, exist_ok=True)
        for item in fp16_staging_dir.iterdir():
            if item.name == "ref_probs.json":
                continue
            shutil.copy2(item, fp16_dir / item.name)
        tokenizer.save_pretrained(fp16_dir)
        results["onnx_fp16"] = benchmark_onnx_model(
            fp16_dir / "model.onnx", tokenizer, TEST_CASES, ref_probs, pause_token_ids=pause_token_ids
        )
        _save_summary(summary_path, results)
        print("  FP16 result:", results["onnx_fp16"])


if __name__ == "__main__":
    main()
