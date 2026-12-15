import { defineConfig } from "vite";

// Hasil build masuk ke ../web, yang dilayani FastAPI (app.py) di /static.
export default defineConfig({
  base: "/static/",
  build: {
    outDir: "../web",
    emptyOutDir: true,
  },
  server: {
    // saat `npm run dev`, permintaan /api diteruskan ke backend FastAPI
    proxy: { "/api": "http://127.0.0.1:8000" },
  },
});
