"""
Least-outstanding-requests streaming proxy for data-parallel vLLM replicas (one per B70).
Usage: python3 scripts/lb.py --port 8000 --backends http://127.0.0.1:8100,http://127.0.0.1:8101
Listens on 127.0.0.1 unless --host says otherwise. With $VLLM_API_KEY set (serve.py does), a request without the key
is refused before its body is read; only /health and CORS preflight pass without it, and those may not carry a body. The
replicas check the forwarded Authorization header again. Bodies are limited to 64 MB as sent, are never unpacked here (a
small one could unpack to gigabytes), and compressed ones are refused.
"""
import argparse
import asyncio
import hashlib
import os
import secrets
import aiohttp
from aiohttp import web

HOP = {"host", "content-length", "transfer-encoding", "connection"}
MAX_BODY = 64 << 20                   # 32 images per request still have to fit


def _digest(key: bytes) -> bytes:
    return hashlib.sha256(key).digest()


def has_key(request, key_digest):
    if key_digest is None:
        return True
    scheme, _, key = request.headers.get("Authorization", "").partition(" ")
    return scheme.lower() == "bearer" and secrets.compare_digest(
        _digest(key.encode("utf-8", "surrogateescape")), key_digest)


def is_open(request):
    """What exl3xpu.require_key lets through without the key."""
    return request.method == "OPTIONS" or request.path == "/health"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--backends", required=True)
    args = ap.parse_args()
    backends = args.backends.split(",")
    inflight = {b: 0 for b in backends}
    key = os.environ.get("VLLM_API_KEY")
    key_digest = _digest(key.encode()) if key else None
    session: dict = {}

    async def on_startup(app):
        session["s"] = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None),
                                             connector=aiohttp.TCPConnector(limit=0))

    async def on_cleanup(app):
        await session["s"].close()

    def refused(status, message):
        # The body was not read, so the connection cannot be reused.
        resp = web.json_response({"error": message}, status=status)
        resp.force_close()
        return resp

    async def proxy(request: web.Request):
        if not has_key(request, key_digest):
            if not is_open(request):
                return refused(401, "Unauthorized")
            if request.can_read_body:
                return refused(413, "A request body needs the API key")
        if any(v.strip().lower() != "identity" for v in request.headers.getall("Content-Encoding", [])):
            return refused(415, "Compressed request bodies are not accepted")
        b = min(backends, key=lambda x: inflight[x])
        inflight[b] += 1
        try:
            body = await request.read()
            headers = {k: v for k, v in request.headers.items() if k.lower() not in HOP}
            async with session["s"].request(request.method, b + request.rel_url.path_qs,
                                            data=body, headers=headers) as r:
                resp = web.StreamResponse(status=r.status,
                                          headers={k: v for k, v in r.headers.items() if k.lower() not in HOP})
                await resp.prepare(request)
                async for chunk in r.content.iter_any():
                    await resp.write(chunk)
                await resp.write_eof()
                return resp
        finally:
            inflight[b] -= 1

    # aiohttp would otherwise unpack a compressed body as it arrives, before proxy() can refuse it.
    app = web.Application(client_max_size=MAX_BODY, handler_args={"auto_decompress": False})
    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)
    app.router.add_route("*", "/{tail:.*}", proxy)
    web.run_app(app, host=args.host, port=args.port, access_log=None)


if __name__ == "__main__":
    main()
