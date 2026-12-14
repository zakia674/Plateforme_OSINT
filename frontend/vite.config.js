import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

export default defineConfig({
  plugins: [react()],
  // SPA mode : toutes les routes inconnues renvoient index.html
  appType: 'spa',
  server: {
    proxy: {
      // Proxy uniquement les préfixes qui correspondent à des endpoints API réels
      // Les routes React (/dashboard, /monitoring, /alerts, etc.) ne sont PAS listées ici
      '/auth':          { target: 'http://127.0.0.1:8000', changeOrigin: true },
      '/admin':         { target: 'http://127.0.0.1:8000', changeOrigin: true },
      '/demo':          { target: 'http://127.0.0.1:8000', changeOrigin: true },
      '/org':           { target: 'http://127.0.0.1:8000', changeOrigin: true },
      '/health':        { target: 'http://127.0.0.1:8000', changeOrigin: true },
      '/ioc-graph':     { target: 'http://127.0.0.1:8000', changeOrigin: true },
      '/ioc':           { target: 'http://127.0.0.1:8000', changeOrigin: true },
      '/history':       { target: 'http://127.0.0.1:8000', changeOrigin: true },
      '/ml-integrity':  { target: 'http://127.0.0.1:8000', changeOrigin: true },
      '/notifications': { target: 'http://127.0.0.1:8000', changeOrigin: true },
      // Routes partagées avec React Router — proxiées seulement si Accept != text/html
      '/investigations': {
        target: 'http://127.0.0.1:8000',
        changeOrigin: true,
        bypass(req) {
          if (req.headers.accept?.includes('text/html')) return '/index.html';
        },
      },
      '/alerts': {
        target: 'http://127.0.0.1:8000',
        changeOrigin: true,
        bypass(req) {
          if (req.headers.accept?.includes('text/html')) return '/index.html';
        },
      },
      '/monitoring': {
        target: 'http://127.0.0.1:8000',
        changeOrigin: true,
        bypass(req) {
          if (req.headers.accept?.includes('text/html')) return '/index.html';
        },
      },
      '/reports': {
        target: 'http://127.0.0.1:8000',
        changeOrigin: true,
        bypass(req) {
          if (req.headers.accept?.includes('text/html')) return '/index.html';
        },
      },
      '/settings': {
        target: 'http://127.0.0.1:8000',
        changeOrigin: true,
        bypass(req) {
          if (req.headers.accept?.includes('text/html')) return '/index.html';
        },
      },
      '/threat-intel': {
        target: 'http://127.0.0.1:8000',
        changeOrigin: true,
        bypass(req) {
          if (req.headers.accept?.includes('text/html')) return '/index.html';
        },
      },
    },
  },
  test: {
    environment: 'jsdom',
    globals: true,
    setupFiles: ['./src/setupTests.js'],
  },
});
