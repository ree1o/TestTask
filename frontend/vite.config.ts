import { defineConfig, loadEnv } from "vite"

export default defineConfig(({ mode }) => ({
  server: {
    proxy: {
      "/api": {
        target: loadEnv(mode, ".", "BACKEND_").BACKEND_URL || "http://127.0.0.1:8000",
        rewrite: path => path.slice(4)
      }
    }
  }
}))
