import { defineConfig, type Plugin } from 'vite';
import react from '@vitejs/plugin-react';

// In dev, /model/* is proxied to the local WebGPU server (python -m http.server 8080 in onnx_q4_webgpu/),
// which avoids CORS. In production, set VITE_MODEL_BASE_URL or pick a source in the UI.
// Production loads ORT's wasm from jsDelivr (see src/engine.ts); keep the >25 MiB binaries out of the deploy.
const stripOrtWasm = (): Plugin => ({
  name: 'strip-ort-wasm',
  apply: 'build',
  generateBundle(_, bundle) {
    for (const name of Object.keys(bundle)) if (/ort-wasm[^/]*\.wasm$/.test(name)) delete bundle[name];
  },
});

export default defineConfig({
  plugins: [react(), stripOrtWasm()],
  server: {
    port: 5173,
    proxy: {
      '/model': {
        target: process.env.MODEL_SERVER ?? 'http://localhost:8080',
        changeOrigin: true,
        rewrite: (p) => p.replace(/^\/model/, ''),
      },
    },
  },
  optimizeDeps: { exclude: ['onnxruntime-web'] },
  build: { target: 'es2022', chunkSizeWarningLimit: 2000 },
});
