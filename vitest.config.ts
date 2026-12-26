import { defineConfig } from 'vitest/config';

export default defineConfig({
  test: {
    include: [
      'packages/*/tests/**/*.test.{ts,tsx}',
      'packages/*/src/**/*.test.{ts,tsx}',
      'examples/**/*.test.{ts,tsx}'
    ],
    exclude: ['**/node_modules/**', '**/dist/**', 'packages/ui/**'],
    coverage: {
      provider: 'v8',
      reporter: ['text', 'html'],
      include: ['packages/*/src/**/*.{ts,tsx}'],
      exclude: ['packages/*/src/**/*.test.{ts,tsx}', 'packages/*/src/index.ts']
    }
  }
});
