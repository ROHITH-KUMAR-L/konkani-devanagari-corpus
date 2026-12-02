import { defineConfig } from "vite";

export default defineConfig({
  // fs.allow: the report page imports plots from results/plots at the repo root
  server: { proxy: { "/api": "http://127.0.0.1:8050" }, fs: { allow: ["../.."] } }
});
