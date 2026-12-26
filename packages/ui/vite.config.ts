import tailwindcss from '@tailwindcss/vite';
import solidPlugin from 'vite-plugin-solid';
import { defineConfig } from 'vitest/config';

export default defineConfig({
  plugins: [tailwindcss(), solidPlugin()],
  test: {
    environment: 'jsdom'
  },
  server: {
    port: 5173,
    host: true,
    proxy: {
      '/api': {
        target: 'http://127.0.0.1:8765',
        changeOrigin: true
      },
      '/assets': {
        target: 'http://127.0.0.1:8765',
        changeOrigin: true
      },
      '/join.sh': {
        target: 'http://127.0.0.1:8765',
        changeOrigin: true
      },
      '/join.ps1': {
        target: 'http://127.0.0.1:8765',
        changeOrigin: true
      },
      '/join.mjs': {
        target: 'http://127.0.0.1:8765',
        changeOrigin: true
      }
    }
  },
  build: {
    target: 'es2022',
    outDir: 'dist',
    assetsDir: '_ui',
    emptyOutDir: true
  }
});
