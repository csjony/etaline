import { defineConfig } from "vite";

export default defineConfig({
  base: process.env.BASE ?? "/etaline/",
  build: { target: "es2022" },
  test: { include: ["test/**/*.test.ts"] },
});
