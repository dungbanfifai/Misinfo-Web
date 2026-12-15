import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

// In dev, forward /api/* to your backend (FastAPI / Express / etc.)
export default defineConfig({
  plugins: [react()],
  server: {
    proxy: {
      '/api': 'http://localhost:8000',
    },
  },
});
