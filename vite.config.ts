import basicSsl from '@vitejs/plugin-basic-ssl';
import { defineConfig } from 'vite';

// `pnpm bench:sort:phone` serves over https so a phone on the LAN gets WebGPU.
export default defineConfig(({ mode }) => ({
  plugins: mode === 'phone' ? [basicSsl()] : [],
  server: { host: true, port: 5175 },
  build: { target: 'es2023' },
}));
