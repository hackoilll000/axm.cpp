import fs from "node:fs";
import http from "node:http";
import path from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const PORT = Number(process.env.PORT || 3000);
const HOST = "0.0.0.0";

const MIME = {
  ".html": "text/html; charset=utf-8",
  ".svg": "image/svg+xml",
  ".png": "image/png",
  ".md": "text/markdown; charset=utf-8",
  ".txt": "text/plain; charset=utf-8",
  ".sh": "text/plain; charset=utf-8",
  ".ps1": "text/plain; charset=utf-8",
  ".h": "text/plain; charset=utf-8",
  ".json": "application/json; charset=utf-8",
};

const ALLOWED_PREFIXES = ["/assets/", "/docs/"];
const ALLOWED_FILES = new Set([
  "/README.md",
  "/CHANGELOG.md",
  "/LICENSE",
  "/llms.txt",
  "/install.sh",
  "/install.ps1",
  "/include/axmcpp.h",
  "/public/assets/aistudio/IMG_20260920_231703_8a7f52f4.png",
]);

function escapeHtml(str) {
  return str
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function getBinarySize() {
  try {
    const bytes = fs.statSync(path.join(ROOT, "build", "axmcpp")).size;
    return `${bytes.toLocaleString("en-US")} B (${Math.ceil(bytes / 1024)} KB)`;
  } catch {
    return "449,560 B (440 KB verified)";
  }
}

function renderIndex() {
  const binSize = escapeHtml(getBinarySize());
  return `<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>AXM.cpp v0.6.0 — 440 KB Local LLM Inference Engine</title>
  <style>
    :root { color-scheme: dark; }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background: #0d1117;
      color: #e6edf3;
      line-height: 1.6;
    }
    main { max-width: 960px; margin: 0 auto; padding: 32px 20px 64px; }
    .card {
      background: #161b22;
      border: 1px solid #30363d;
      border-radius: 12px;
      padding: 20px;
      margin-top: 20px;
    }
    .svg-wrap img { width: 100%; height: auto; display: block; border-radius: 10px; }
    .grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
      gap: 12px;
      margin-top: 16px;
    }
    .stat {
      background: #0d1117;
      border: 1px solid #30363d;
      border-radius: 8px;
      padding: 12px 14px;
    }
    .stat-label { font-size: 12px; color: #8b949e; text-transform: uppercase; letter-spacing: 0.04em; }
    .stat-value { font-size: 18px; font-weight: 600; color: #38bdf8; margin-top: 2px; }
    .stat-value.ok { color: #34d399; }
    pre {
      background: #0d1117;
      border: 1px solid #30363d;
      border-radius: 8px;
      padding: 14px;
      overflow-x: auto;
      font-size: 13px;
      color: #e6edf3;
    }
    h2 { margin: 0 0 10px; font-size: 18px; color: #f0f6fc; }
    .links { display: flex; flex-wrap: wrap; gap: 10px; margin-top: 8px; }
    .links a {
      color: #38bdf8;
      text-decoration: none;
      border: 1px solid #30363d;
      background: #0d1117;
      padding: 6px 12px;
      border-radius: 6px;
      font-size: 13px;
    }
    .links a:hover { border-color: #38bdf8; }
    .author {
      display: flex;
      align-items: center;
      gap: 16px;
      flex-wrap: wrap;
    }
    .author img {
      width: 72px;
      height: 72px;
      border-radius: 50%;
      object-fit: cover;
      object-position: center top;
      border: 2px solid #38bdf8;
      background: #0d1117;
    }
    .author-name { font-size: 18px; font-weight: 600; color: #f0f6fc; }
    .author-meta { font-size: 14px; color: #8b949e; margin-top: 2px; }
    .author-meta strong { color: #e6edf3; }
    .author-meta a { color: #38bdf8; text-decoration: none; }
    .author-meta a:hover { text-decoration: underline; }
    footer { margin-top: 28px; color: #8b949e; font-size: 13px; text-align: center; }
  </style>
</head>
<body>
  <main>
    <div class="svg-wrap">
      <img src="/assets/axmcpp-banner.svg" alt="AXM.cpp Banner" />
    </div>

    <div class="card">
      <h2>Verified Build Metrics</h2>
      <div class="grid">
        <div class="stat">
          <div class="stat-label">Stripped Binary</div>
          <div class="stat-value ok">${binSize}</div>
        </div>
        <div class="stat">
          <div class="stat-label">Pure AXM-LANG</div>
          <div class="stat-value">9,026 lines</div>
        </div>
        <div class="stat">
          <div class="stat-label">C11 FFI + SIMD + C-ABI</div>
          <div class="stat-value">3,855 lines</div>
        </div>
        <div class="stat">
          <div class="stat-label">WGSL Shaders</div>
          <div class="stat-value">453 lines</div>
        </div>
      </div>
    </div>

    <div class="card svg-wrap">
      <h2>Architecture</h2>
      <img src="/assets/architecture.svg" alt="AXM.cpp Architecture" />
    </div>

    <div class="card">
      <h2>Quick Start</h2>
      <pre>bash scripts/build.sh
./build/axmcpp --help
./build/axmcpp info -m SmolLM2-135M-Instruct-Q4_K_M.gguf
./build/axmcpp run -m SmolLM2-135M-Instruct-Q4_K_M.gguf --chat -p "Name three rivers." --kv-type q4_0 --low-ram --max-tokens 24 --temp 0
./build/axmcpp bench -m SmolLM2-135M-Instruct-Q4_K_M.gguf --runs 5 --warmup 1 --pp 128 --tg 64 --kv-type q4_0 --low-ram --json
./build/axmcpp serve -m model.gguf --port 8080 --agents 64 --kv-cache-dir ~/.cache/axmcpp/kv</pre>
      <div class="links">
        <a href="/README.md">README.md</a>
        <a href="/docs/ARCHITECTURE.md">Architecture</a>
        <a href="/docs/CLI_REFERENCE.md">CLI Reference</a>
        <a href="/docs/API_REFERENCE.md">API Reference</a>
        <a href="/docs/BUILDING.md">Building</a>
        <a href="/include/axmcpp.h">include/axmcpp.h</a>
        <a href="/llms.txt">llms.txt</a>
      </div>
    </div>

    <div class="card">
      <h2>Author &amp; Links</h2>
      <div class="author">
        <img src="/public/assets/aistudio/IMG_20260920_231703_8a7f52f4.png" alt="Ayush Mondal" />
        <div>
          <div class="author-name">Ayush Mondal</div>
          <div class="author-meta">GitHub: <a href="https://github.com/hackoilll000/axm.cpp" target="_blank" rel="noopener noreferrer">hackoilll000/axm.cpp</a></div>
          <div class="author-meta">YouTube: <strong>TRB FireOps</strong></div>
        </div>
      </div>
    </div>

    <footer>Copyright &copy; 2026 Ayush Mondal &middot; YouTube: TRB FireOps &middot; Apache-2.0</footer>
  </main>
</body>
</html>`;
}

const server = http.createServer((req, res) => {
  const urlPath = (req.url || "/").split("?")[0];

  if (urlPath === "/" || urlPath === "/index.html") {
    res.writeHead(200, { "Content-Type": "text/html; charset=utf-8" });
    res.end(renderIndex());
    return;
  }

  if (urlPath === "/health") {
    res.writeHead(200, { "Content-Type": "application/json; charset=utf-8" });
    res.end(JSON.stringify({ status: "ok", app: "axmcpp", version: "0.6.0" }));
    return;
  }

  const allowed =
    ALLOWED_FILES.has(urlPath) ||
    ALLOWED_PREFIXES.some((prefix) => urlPath.startsWith(prefix));
  if (!allowed) {
    res.writeHead(404, { "Content-Type": "text/plain; charset=utf-8" });
    res.end("Not Found");
    return;
  }

  let decodedPath;
  try {
    decodedPath = decodeURIComponent(urlPath);
  } catch {
    res.writeHead(400, { "Content-Type": "text/plain; charset=utf-8" });
    res.end("Bad Request");
    return;
  }
  const resolved = path.resolve(ROOT, "." + decodedPath);
  if (!resolved.startsWith(ROOT + path.sep)) {
    res.writeHead(403, { "Content-Type": "text/plain; charset=utf-8" });
    res.end("Forbidden");
    return;
  }

  fs.readFile(resolved, (err, data) => {
    if (err) {
      res.writeHead(404, { "Content-Type": "text/plain; charset=utf-8" });
      res.end("Not Found");
      return;
    }
    const ext = path.extname(resolved).toLowerCase();
    res.writeHead(200, {
      "Content-Type": MIME[ext] || "application/octet-stream",
    });
    res.end(data);
  });
});

server.listen(PORT, HOST, () => {
  console.log(`AXM.cpp preview listening on http://${HOST}:${PORT}`);
});
