#!/usr/bin/env python3
"""Production FastAPI microservice for Jevma-4-E2B-it with JevBench (/v1/systemone) support."""

from __future__ import annotations

import argparse
import json
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(title="Jevma-4-E2B-it Decision Server", version="0.1.0")
_MODEL: Any = None
_MODEL_ID: str = "p-hoep/jevma-4-E2B-it"


class DecideRequest(BaseModel):
    context: str = Field(default="")
    choices: list[str] = Field(..., min_length=2, max_length=64)
    question: str | None = None
    key_style: str = "alpha"


class SystemOneRequest(BaseModel):
    model: str | None = None
    state: str | None = None
    context: str | None = None
    question: str | None = None
    options: list[str] | None = None
    choices: list[str] | None = None


@app.get("/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "model": _MODEL_ID, "loaded": _MODEL is not None}


@app.post("/v1/decide")
async def decide(req: DecideRequest) -> dict[str, Any]:
    if _MODEL is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return _MODEL.decide(
        context=req.context,
        choices=req.choices,
        question=req.question,
        key_style=req.key_style,
    )


def _as_text(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, str):
        return val
    return json.dumps(val, ensure_ascii=False)


def _solve_systemone_question(state: Any, q: dict[str, Any]) -> dict[str, Any]:
    """Evaluate a single TypeSafe / JevBench question object (noul, choice, or score)."""
    state_str = _as_text(state)
    qtype = q.get("type", "choice")
    instructions = _as_text(q.get("instructions") or q.get("question") or "")
    criteria = q.get("criteria")

    if qtype == "noul":
        q_text = instructions
        if isinstance(criteria, dict):
            false_desc = _as_text(criteria.get("false", ""))
            true_desc = _as_text(criteria.get("true", ""))
            if false_desc or true_desc:
                q_text = f"{instructions}\nfalse: {false_desc}\ntrue: {true_desc}".strip()
        res = _MODEL.decide(context=state_str, choices=["false", "true"], question=q_text)
        p_true = float(res["raw_probabilities"][1])
        return {"type": "noul", "noul": max(0.0, min(1.0, p_true))}

    if qtype == "choice":
        raw_opts = q.get("options")
        if isinstance(raw_opts, dict):
            keys = [str(k) for k in raw_opts.keys()]
            choice_texts = [f"{k}: {_as_text(v)}" if v else str(k) for k, v in raw_opts.items()]
        elif isinstance(raw_opts, list):
            keys, choice_texts = [], []
            for o in raw_opts:
                if isinstance(o, dict):
                    k = str(o.get("id") or o.get("label") or o.get("name") or o.get("key") or _as_text(o))
                    desc = _as_text(o.get("description") or o.get("criteria") or o.get("text") or "")
                    keys.append(k)
                    choice_texts.append(f"{k}: {desc}" if desc else k)
                else:
                    keys.append(str(o))
                    choice_texts.append(str(o))
        elif isinstance(criteria, dict):
            keys = [str(k) for k in criteria.keys()]
            choice_texts = [f"{k}: {_as_text(v)}" if v else str(k) for k, v in criteria.items()]
        else:
            raise HTTPException(status_code=400, detail="choice question missing options/criteria")

        max_c = getattr(_MODEL, "max_choices", 10)
        active_keys = keys if max_c is None else keys[:max_c]
        active_texts = choice_texts if max_c is None else choice_texts[:max_c]
        res = _MODEL.decide(context=state_str, choices=active_texts, question=instructions)
        probs = res["raw_probabilities"]
        prob_map = {k: float(p) for k, p in zip(active_keys, probs)}
        for extra_k in keys[len(active_keys):]:
            prob_map[extra_k] = 0.0
        best_key = active_keys[res["best_index"]]
        return {
            "type": "choice",
            "choice": best_key,
            "probabilities": prob_map,
        }

    if qtype == "score":
        if isinstance(criteria, list) and criteria:
            keys = [str(i) for i in range(len(criteria))]
            choice_texts = [f"{i}: {_as_text(c)}" for i, c in enumerate(criteria)]
        elif isinstance(criteria, dict) and criteria:
            keys = [str(k) for k in criteria.keys()]
            choice_texts = [f"{k}: {_as_text(v)}" for k, v in criteria.items()]
        elif isinstance(q.get("options"), list) and q["options"]:
            keys = [str(o) for o in q["options"]]
            choice_texts = keys
        else:
            keys = [str(i) for i in range(6)]
            choice_texts = keys

        max_c = getattr(_MODEL, "max_choices", 10)
        active_keys = keys if max_c is None else keys[:max_c]
        active_texts = choice_texts if max_c is None else choice_texts[:max_c]
        res = _MODEL.decide(context=state_str, choices=active_texts, question=instructions)
        probs = res["raw_probabilities"]
        prob_map = {k: float(p) for k, p in zip(active_keys, probs)}
        for extra_k in keys[len(active_keys):]:
            prob_map[extra_k] = 0.0
        return {
            "type": "score",
            "score": int(res["best_index"]),
            "probabilities": prob_map,
        }

    raise HTTPException(status_code=400, detail=f"Unsupported question type: {qtype}")


@app.post("/v1/systemone")
async def systemone(payload: dict[str, Any]) -> dict[str, Any]:
    """JevBench / TypeSafe native `/v1/systemone` endpoint."""
    if _MODEL is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    state = payload.get("state")
    if state is None:
        state = payload.get("context") or ""

    # Native JevBench TypeSafeAdapter format: {"state": ..., "questions": {"decision": {...}}}
    questions = payload.get("questions")
    if isinstance(questions, dict):
        answers = {qname: _solve_systemone_question(state, qspec) for qname, qspec in questions.items()}
        return {
            "model": payload.get("model") or _MODEL_ID,
            "answers": answers,
            "usage": {"prompt_tokens": 0, "completion_tokens": 0},
        }

    # Flat fallback format: {"state": ..., "options": [...]}
    options = payload.get("options") or payload.get("choices") or ["false", "true"]
    max_c = getattr(_MODEL, "max_choices", 10)
    if len(options) < 2 or (max_c is not None and len(options) > max_c):
        bound = f"between 2 and {max_c}" if max_c is not None else "at least 2"
        raise HTTPException(status_code=400, detail=f"Options count must be {bound}")
    res = _MODEL.decide(context=state, choices=options, question=payload.get("question"))
    return {
        "model": payload.get("model") or _MODEL_ID,
        "options": options,
        "probabilities": res["raw_probabilities"],
        "best_index": res["best_index"],
        "best_option": res["best_choice"],
        "latency_ms": res["latency_ms"],
    }


@app.post("/v1/chat/completions")
async def chat_completions(payload: dict[str, Any]) -> dict[str, Any]:
    """OpenAI-compatible drop-in proxy when choices are passed via extra_body or metadata."""
    if _MODEL is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    messages = payload.get("messages", [])
    context = "\n".join(m.get("content", "") for m in messages if isinstance(m.get("content"), str))
    choices = payload.get("choices") or payload.get("options") or ["false", "true"]
    res = _MODEL.decide(context=context, choices=choices, question=payload.get("question"))
    return {
        "id": "jevmma-decision",
        "object": "chat.completion",
        "model": payload.get("model", _MODEL_ID),
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": res["best_choice"]},
                "finish_reason": "stop",
            }
        ],
        "decision": res,
    }


class JevmmaONNX:
    """Lightweight ONNX Runtime wrapper matching Jevmma.decide() for serving & JevBench (v1 & L25-v2)."""

    def __init__(self, model_path: str):
        from pathlib import Path
        import time

        import numpy as np
        import onnxruntime as ort
        from transformers import AutoTokenizer

        from jevmma.prompting import encode_with_option_spans, format_decision_prompt

        self._np = np
        self._time = time
        self._format_prompt = format_decision_prompt
        self._encode_spans = encode_with_option_spans

        p = Path(model_path)
        if not p.exists():
            import shutil
            from huggingface_hub import snapshot_download

            snap_dir = Path(snapshot_download(repo_id=model_path))
            # Materialize real (non-symlink) files so ONNX Runtime's external-data check
            # sees model.onnx and model.onnx.data in the exact same directory.
            safe_id = "".join(c if c.isalnum() or c in "-_." else "_" for c in model_path)
            local_cache = Path("/tmp/jevmma_onnx_models") / safe_id
            local_cache.mkdir(parents=True, exist_ok=True)
            for item in snap_dir.iterdir():
                if item.is_file():
                    dst = local_cache / item.name
                    if not dst.exists() or dst.is_symlink():
                        if dst.is_symlink():
                            dst.unlink()
                        shutil.copy2(item.resolve(), dst)
            p = local_cache
        onnx_file = p if p.is_file() else (p / "model.onnx")
        model_dir = onnx_file.parent
        if not onnx_file.exists():
            raise FileNotFoundError(f"ONNX model not found at {onnx_file}")

        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        avail = ort.get_available_providers()
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if "CUDAExecutionProvider" in avail else ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(str(onnx_file), providers=providers)
        input_names = {inp.name for inp in self.session.get_inputs()}
        self.is_equivariant = "opt_end_indices" in input_names
        self.max_choices: int | None = None if self.is_equivariant else 10
        self.pause_token_ids: list[int] = []
        eq_cfg = model_dir / "equivariant_head_config.json"
        if eq_cfg.is_file():
            self.pause_token_ids = list(json.loads(eq_cfg.read_text(encoding="utf-8")).get("pause_token_ids", []))
        print(
            f"Loaded ONNX model {onnx_file} (v2_equivariant={self.is_equivariant}, pause={self.pause_token_ids}) "
            f"with providers: {self.session.get_providers()}"
        )

    def decide(
        self,
        context: str,
        choices: list[str],
        question: str | None = None,
        key_style: str = "alpha",
    ) -> dict[str, Any]:
        np = self._np
        if self.is_equivariant:
            ids, opt_ends, dec_idx = self._encode_spans(
                self.tokenizer,
                context=context,
                choices=choices,
                question=question,
                key_style=key_style,
                max_length=2048,
                pause_token_ids=self.pause_token_ids,
            )
            feeds = {
                "input_ids": np.array([ids], dtype=np.int64),
                "attention_mask": np.ones((1, len(ids)), dtype=np.int64),
                "opt_end_indices": np.array([opt_ends], dtype=np.int64),
                "opt_mask": np.ones((1, len(choices)), dtype=np.bool_),
                "decision_idx": np.array([dec_idx], dtype=np.int64),
            }
            t0 = self._time.perf_counter()
            logits = self.session.run(["logits"], feeds)[0][0].astype(np.float64)
            latency_ms = (self._time.perf_counter() - t0) * 1000.0
        else:
            prompt = self._format_prompt(
                context=context,
                choices=choices,
                question=question,
                key_style=key_style,
                use_gemma_turns=True,
            )
            enc = self.tokenizer(prompt, return_tensors="np", truncation=True, max_length=2048)
            feeds = {
                "input_ids": enc["input_ids"].astype(np.int64),
                "attention_mask": enc["attention_mask"].astype(np.int64),
            }
            t0 = self._time.perf_counter()
            logits = self.session.run(["logits"], feeds)[0][0, : len(choices)].astype(np.float64)
            latency_ms = (self._time.perf_counter() - t0) * 1000.0

        logits = logits - np.max(logits)
        exp_l = np.exp(logits)
        probs = (exp_l / np.sum(exp_l)).tolist()
        best_idx = int(np.argmax(probs))
        return {
            "choices": list(choices),
            "probabilities": {c: float(p) for c, p in zip(choices, probs)},
            "raw_probabilities": [float(p) for p in probs],
            "best_index": best_idx,
            "best_choice": choices[best_idx],
            "latency_ms": round(latency_ms, 2),
        }


def main() -> None:
    global _MODEL, _MODEL_ID
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="p-hoep/jevma-4-E2B-it")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile(mode='reduce-overhead') for lower latency")
    parser.add_argument("--mlx", action="store_true", help="Use Apple Silicon MLX backend (JevmmaMLX) instead of PyTorch")
    parser.add_argument("--onnx", action="store_true", help="Use ONNX Runtime backend (JevmmaONNX) for exported ONNX models")
    args = parser.parse_args()

    from pathlib import Path

    _MODEL_ID = args.model
    model_path = Path(args.model)
    is_onnx = args.onnx or args.model.endswith(".onnx") or (model_path.is_dir() and (model_path / "model.onnx").exists())

    if is_onnx:
        print(f"Loading Jevma ONNX model: {_MODEL_ID} ...")
        _MODEL = JevmmaONNX(_MODEL_ID)
    elif args.mlx:
        import sys

        sys.path.insert(0, str(Path(__file__).resolve().parent / "hf_bundle"))
        from jevmma_mlx import JevmmaMLX

        print(f"Loading Jevma MLX model: {_MODEL_ID} ...")
        _MODEL = JevmmaMLX.from_pretrained(_MODEL_ID)
    else:
        from jevmma import Jevmma

        print(f"Loading Jevma model: {_MODEL_ID} (compile={args.compile}) ...")
        _MODEL = Jevmma.from_pretrained(_MODEL_ID, compile_model=args.compile)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
