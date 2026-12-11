import basicSsl from '@vitejs/plugin-basic-ssl';
import { defineConfig } from 'vite';

export default defineConfig(({ mode }) => ({
  // Relative asset URLs, so the build works under GitHub Pages' /webgpu-radix-onesweep/.
  base: './',
  plugins: mode === 'phone' ? [basicSsl()] : [],
  server: { host: true, port: 5175 },
  build: { target: 'es2023', rolldownOptions: { input: { index: 'index.html', bench: 'bench.html' } } },
}));
