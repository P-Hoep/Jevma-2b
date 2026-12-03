# Jevma Playground (web)

React + Vite interface for testing the Jevma-4-E2B-it-L25 ONNX model in the browser via WebGPU (WASM fallback).
Design mockup: `design/playground.figcraft` / `design/playground.png`.

## Local dev

```bash
# 1. Serve the model folder (already the setup used by demo_browser.html)
python -m http.server 8080 --directory ../onnx_q4_webgpu

# 2. Run the app — /model is proxied to localhost:8080 (override with MODEL_SERVER=...)
npm install
npm run dev   # http://localhost:5173
```

## Model source

The app fetches `<base>/model.onnx` and `<base>/model.onnx.data` (1.86 GB), streams them with progress,
and caches them in Cache Storage so repeat visits skip the download. The tokenizer comes from the
`p-hoep/jevma-4-E2B-it-L25` Hugging Face repo.

- Default (dev and prod): `VITE_MODEL_BASE_URL` in `.env`, the Hugging Face `onnx/` folder. To use a local server instead, set the URL to `/model` in the model-source popover (proxied to localhost:8080).
- Users can override it in the
  model-source popover (persisted in localStorage).
- The host must send CORS headers. Cloudflare Pages can't host the weights itself (25 MiB per-file limit);
  use a Hugging Face repo (`https://huggingface.co/<repo>/resolve/main`) or an R2 bucket with CORS.

## Deploy

```bash
npm run deploy   # model URL comes from .env
```

Deploys `dist/` to the `jevma-playground` Cloudflare Pages project. The Hugging Face Space is a second build
(`npm run deploy:space`); see [DEPLOY.md](DEPLOY.md) for which changes need which site redeployed.
