/// <reference types="vite/client" />
interface ImportMetaEnv {
  readonly VITE_MODEL_BASE_URL?: string;
}

declare module 'onnxruntime-web/webgpu' {
  export * from 'onnxruntime-common';
}
