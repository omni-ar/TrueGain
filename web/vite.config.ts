import { defineConfig } from 'vite';
import { numbers } from './plugins/numbers.ts';

// Hot reload is off on purpose: screenshots and long shader builds must not be interrupted by edits elsewhere.
export default defineConfig({
  base: './',
  cacheDir: process.env.VITE_CACHE ?? 'node_modules/.vite',
  plugins: [numbers()],
  optimizeDeps: { exclude: ['onnxruntime-web'] },
  server: { fs: { allow: ['..'] }, port: 5173, strictPort: true, hmr: false },
  build: { target: 'es2022', chunkSizeWarningLimit: 1200, rollupOptions: { input: { main: 'index.html', check: 'check.html', log: 'log.html' } } },
});
