# Deploying the Jevma sites

One codebase in `web/`, two sites. They share the playground, engine, presets and model URL, so **most changes
need both sites redeployed**.

| Site | What it is | Build | Output | Deploy |
| --- | --- | --- | --- | --- |
| Cloudflare Pages `jevma-playground` (https://jevma-playground.pages.dev) | Landing page (`src/App.tsx`) | `npm run build` | `dist/` | `npm run deploy` |
| HF Space `p-hoep/jevma-playground` (https://huggingface.co/spaces/p-hoep/jevma-playground) | Compact tool page (`src/space/`) | `npm run build:space` | `dist-space/` | `npm run deploy:space` |

Both at once: `npm run deploy:all` (run in `web/`).

Prerequisites: `wrangler` logged in to Cloudflare; `huggingface_hub` installed for `python3` and logged in as
`p-hoep` (`hf auth login`).

## What to redeploy when

| You changed… | Cloudflare | HF Space |
| --- | :-: | :-: |
| `src/components/Playground.tsx`, `src/engine.ts`, `src/eval.ts` | ✅ | ✅ |
| `src/presets.ts` (demo questions) | ✅ | ✅ |
| `src/components/DemoTabs.tsx`, `src/components/BlockEscape.tsx`, `src/game/*` (Playground / Block Escape tabs) | ✅ | ✅ |
| `public/jevma-mark.png`, `public/favicon.png`, `public/apple-touch-icon.png` (logo) | ✅ | ✅ |
| `.env` (`VITE_MODEL_BASE_URL`, the model the browser loads) | ✅ | ✅ |
| `src/styles.css` (shared tokens and playground styles) | ✅ | ✅ |
| `src/data.ts` → `JEVBENCH` (benchmark numbers) | ✅ | ✅ (Space shows the L25 rows) |
| `src/data.ts` → other exports (`VARIANTS`, `HEADLINE_STATS`, …) | ✅ | — |
| `src/App.tsx`, `src/components/GroupedBars.tsx`, `.env.production` | ✅ | — |
| `src/space/*`, `.env.space`, `scripts/deploy_hf_space.py` (incl. the Space README/front matter) | — | ✅ |
| `package.json` dependencies (e.g. `onnxruntime-web`) | ✅ | ✅ |
| `public/*`, `index.html` | ✅ | ✅ |

**Rule of thumb:** if unsure, run `npm run deploy:all`. Redeploying an unchanged site is harmless.

## When the model on Hugging Face changes

The ONNX model (`p-hoep/jevma-4-E2B-it-L25-v2-ONNX-Q4`; L25-v2 graphs take option spans + pause tokens, see `encodeWithOptionSpans` in `src/engine.ts`) is fetched at runtime, so re-uploading weights to the
same URL needs no rebuild. However, browsers that already cached the old weights keep using them until the
cache name in `src/engine.ts` (`CACHE_NAME`) is bumped. Do this when you replace the weights:

1. Bump `CACHE_NAME` in `src/engine.ts` (e.g. `jevma-model-v4` → `v5`) and add the old name to `STALE_CACHES`.
2. Re-check the demo questions on **WebGPU**: `npm run dev`, then in the browser console run
   `await __jevmmaEval()` (every row should have `correct: true`). Remove or replace any that fail.
3. Update the size label in `Playground.tsx` / `App.tsx` and the numbers in `src/data.ts` if they changed.
4. `npm run deploy:all`.

## Known pitfall

`onnxruntime-web` 1.21.0 produced near-random outputs on WebGPU (Apple Metal) for this model
(`GatherBlockQuantized` + `MatMulNBits`), while WASM/CPU were correct. 1.31.1 fixes it. After any ORT upgrade
or model re-export, compare `__jevmmaEval()` on WebGPU against the WASM backend before deploying.
