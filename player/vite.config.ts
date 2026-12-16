import { defineConfig } from "vite";

// Dev server: /api goes to the FastAPI backend (Phase 9); the player itself needs no backend.
export default defineConfig({
  server: { proxy: { "/api": "http://127.0.0.1:8000" } },
});
