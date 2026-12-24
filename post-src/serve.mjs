import { createServer } from 'node:http'
import { readFile, realpath } from 'node:fs/promises'
import { gzipSync } from 'node:zlib'
import { extname, join, sep } from 'node:path'
import { fileURLToPath } from 'node:url'

const root = await realpath(fileURLToPath(new URL('../post', import.meta.url)))
const port = Number(process.argv[2] || 8899)
const types = {
  '.zip': 'application/zip',
  '.bin': 'application/octet-stream',
  '.html': 'text/html; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.webp': 'image/webp',
  '.png': 'image/png',
  '.woff2': 'font/woff2',
  '.csv': 'text/csv; charset=utf-8',
  '.txt': 'text/plain; charset=utf-8',
}
const compressible = new Set(['.html', '.css', '.js', '.csv', '.txt'])

async function find(pathname) {
  const path = await realpath(join(root, pathname === '/' ? 'index.html' : pathname))
  if (!path.startsWith(root + sep) || !types[extname(path)]) throw new Error('Not served')
  return { extension: extname(path), body: await readFile(path) }
}

createServer(async (request, response) => {
  if (request.method !== 'GET' && request.method !== 'HEAD') {
    response.writeHead(405, { Allow: 'GET, HEAD' }).end()
    return
  }
  try {
    const { extension, body } = await find(decodeURIComponent(new URL(request.url, 'http://local').pathname))
    const zipped = compressible.has(extension) && /\bgzip\b/.test(request.headers['accept-encoding'] || '')
    const payload = zipped ? gzipSync(body) : body
    response.writeHead(200, {
      'Content-Type': types[extension],
      'Content-Length': payload.length,
      'Cache-Control': extension === '.html' ? 'no-cache' : 'public, max-age=3600',
      'X-Content-Type-Options': 'nosniff',
      'Referrer-Policy': 'strict-origin-when-cross-origin',
      Vary: 'Accept-Encoding',
      ...(zipped ? { 'Content-Encoding': 'gzip' } : {}),
    })
    response.end(request.method === 'HEAD' ? undefined : payload)
  } catch {
    response.writeHead(404, { 'Content-Type': 'text/plain; charset=utf-8' }).end('Not found')
  }
}).listen(port, '127.0.0.1', () => console.log(`Serving ${root} on ${port}`))
