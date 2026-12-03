import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

// In dev, /model/* is proxied to the local WebGPU server (python -m http.server 8080 in onnx_q4_webgpu/),
// which avoids CORS. In production, set VITE_MODEL_BASE_URL or pick a source in the UI.
export default defineConfig({
  plugins: [react()],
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
