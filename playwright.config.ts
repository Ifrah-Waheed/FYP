import { defineConfig } from '@playwright/test';
import { randomUUID } from 'node:crypto';
import { resolve } from 'node:path';

process.env.RETINACARE_TEST_PASSWORD ??= randomUUID();

export default defineConfig({
  testDir: './tests',
  testMatch: '**/*.spec.ts',
  workers: 1,
  timeout: 60000,
  expect: { timeout: 15000 },
  use: { baseURL: 'http://127.0.0.1:5174', channel: 'msedge' },
  webServer: [
    { command: '"' + resolve('.venv', 'Scripts', 'python.exe') + '" -m tests.browser_server', url: 'http://127.0.0.1:8001/api/config' },
    { command: 'npm.cmd run dev -- --port 5174', url: 'http://127.0.0.1:5174/', env: { RETINACARE_API_TARGET: 'http://127.0.0.1:8001' } },
  ],
});
