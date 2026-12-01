#!/usr/bin/env python3
"""Production FastAPI microservice for Jevma-4-E2B-it with JevBench (/v1/systemone) support."""

from __future__ import annotations

import argparse
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from jevmma import Jevmma

app = FastAPI(title="Jevma-4-E2B-it Decision Server", version="0.1.0")
_MODEL: Jevmma | None = None
_MODEL_ID: str = "p-hoep/jevma-4-E2B-it"


class DecideRequest(BaseModel):
    context: str = Field(default="")
    choices: list[str] = Field(..., min_length=2, max_length=10)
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
def decide(req: DecideRequest) -> dict[str, Any]:
    if _MODEL is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return _MODEL.decide(
        context=req.context,
        choices=req.choices,
        question=req.question,
        key_style=req.key_style,
    )


@app.post("/v1/systemone")
def systemone(req: SystemOneRequest) -> dict[str, Any]:
    """JevBench / BenchmarkHeaven compatible typed probabilistic decision endpoint."""
    if _MODEL is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    context = req.state if req.state is not None else (req.context or "")
    options = req.options or req.choices or ["false", "true"]
    if not (2 <= len(options) <= 10):
        raise HTTPException(status_code=400, detail="Options count must be between 2 and 10")

    res = _MODEL.decide(context=context, choices=options, question=req.question)
    return {
        "model": req.model or _MODEL_ID,
        "options": options,
        "probabilities": res["raw_probabilities"],
        "best_index": res["best_index"],
        "best_option": res["best_choice"],
        "latency_ms": res["latency_ms"],
    }


@app.post("/v1/chat/completions")
def chat_completions(payload: dict[str, Any]) -> dict[str, Any]:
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


def main() -> None:
    global _MODEL, _MODEL_ID
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="p-hoep/jevma-4-E2B-it")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    _MODEL_ID = args.model
    print(f"Loading Jevma model: {_MODEL_ID} ...")
    _MODEL = Jevmma.from_pretrained(_MODEL_ID)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
