import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PORT = Number(process.env.PORT) || 3000;
const HOST = '0.0.0.0';

const MIME_TYPES = {
  '.html': 'text/html; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.mjs': 'application/javascript; charset=utf-8',
  '.wasm': 'application/wasm',
  '.json': 'application/json; charset=utf-8',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.svg': 'image/svg+xml',
  '.ico': 'image/x-icon',
  '.wgsl': 'text/plain; charset=utf-8',
};

function getStaticRoot() {
  const distDir = path.join(__dirname, 'dist');
  if (fs.existsSync(path.join(distDir, 'index.html'))) {
    return distDir;
  }
  return path.join(__dirname, 'web');
}

const server = http.createServer((req, res) => {
  const urlPath = (req.url || '/').split('?')[0];
  let relPath = urlPath === '/' ? 'index.html' : urlPath.replace(/^\/+/, '');
  try {
    relPath = decodeURIComponent(relPath);
  } catch {
    res.writeHead(400, { 'Content-Type': 'text/plain; charset=utf-8' });
    res.end('Bad Request');
    return;
  }

  const staticRoot = getStaticRoot();
  const resolved = path.resolve(staticRoot, relPath);
  if (!resolved.startsWith(staticRoot + path.sep) && resolved !== staticRoot) {
    res.writeHead(403, { 'Content-Type': 'text/plain; charset=utf-8' });
    res.end('Forbidden');
    return;
  }

  if (fs.existsSync(resolved) && fs.statSync(resolved).isFile()) {
    const ext = path.extname(resolved).toLowerCase();
    const contentType = MIME_TYPES[ext] || 'application/octet-stream';
    res.writeHead(200, {
      'Content-Type': contentType,
      'Cache-Control': 'no-cache',
    });
    fs.createReadStream(resolved).pipe(res);
    return;
  }

  // If the compiled Rust/WASM bundle hasn't been built yet in this Node-only container,
  // return a valid ES module so web/index.html displays a clear status banner instead of a 404.
  if (relPath === 'pkg/solar_sdf_engine.js') {
    res.writeHead(200, {
      'Content-Type': 'application/javascript; charset=utf-8',
      'Cache-Control': 'no-cache',
    });
    res.end(
      `export default async function init() {\n` +
        `  throw new Error('Compiled WASM bundle (pkg/solar_sdf_engine.js) not found. This preview environment is Node.js-only and does not include Rust/cargo; build the WASM bundle locally with ./build.ps1 to populate dist/pkg/.');\n` +
        `}\n`
    );
    return;
  }

  res.writeHead(404, { 'Content-Type': 'text/plain; charset=utf-8' });
  res.end('Not Found');
});

server.listen(PORT, HOST, () => {
  console.log(`Dev server listening on http://${HOST}:${PORT} (serving ${getStaticRoot()})`);
});
