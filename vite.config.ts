import { defineConfig } from 'vite';
import tailwindcss from '@tailwindcss/vite';

export default defineConfig({
  plugins: [tailwindcss()],
  server: {
    port: 5173,
    strictPort: true,
    proxy: { '/api': process.env.RETINACARE_API_TARGET ?? 'http://127.0.0.1:8000' },
    fs: { deny: ['.env', '.env.*', '**/.git/**', '**/data/**', '**/*.sqlite3*', '**/.venv/**', '**/backend/**', '**/tests/**', '*.{crt,pem}'] },
  },
});
