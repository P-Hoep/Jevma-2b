import { StrictMode, Suspense, lazy } from 'react';
import { createRoot } from 'react-dom/client';
import './styles.css';

// `vite build --mode space` builds the Hugging Face Space variant; every other mode builds the landing page.
const Root = import.meta.env.MODE === 'space' ? lazy(() => import('./space/SpaceApp')) : lazy(() => import('./App'));

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <Suspense fallback={null}>
      <Root />
    </Suspense>
  </StrictMode>,
);
