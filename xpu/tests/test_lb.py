"""
The load balancer refuses a request without the key, a compressed body and an oversized one before reading it into
memory, and forwards everything else unchanged. Its peak memory is measured, so Linux only.

python3 tests/test_lb.py      # needs only aiohttp: no GPU, vLLM or torch
"""
import asyncio, gzip, os, socket, subprocess, sys

import aiohttp
from aiohttp import web

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KEY = "test-key-1"
AUTH = {"Authorization": f"Bearer {KEY}"}


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def peak_mb(pid):
    with open(f"/proc/{pid}/status") as f:
        return next(int(line.split()[1]) >> 10 for line in f if line.startswith("VmHWM"))


async def check(key):
    seen = []

    async def backend(request):
        seen.append((request.path_qs, request.headers.get("Authorization"), len(await request.read())))
        return web.Response(text="answer")

    app = web.Application(client_max_size=1 << 30)
    app.router.add_route("*", "/{tail:.*}", backend)
    runner = web.AppRunner(app)
    await runner.setup()
    back, port = free_port(), free_port()
    await web.TCPSite(runner, "127.0.0.1", back).start()
    env = {k: v for k, v in os.environ.items() if k != "VLLM_API_KEY"} | ({"VLLM_API_KEY": key} if key else {})
    lb = subprocess.Popen([sys.executable, os.path.join(ROOT, "scripts", "lb.py"), "--port", str(port),
                           "--backends", f"http://127.0.0.1:{back}"], env=env, stdout=subprocess.DEVNULL)
    url = f"http://127.0.0.1:{port}"
    try:
        async with aiohttp.ClientSession() as s:
            for _ in range(100):
                try:
                    await (await s.get(url + "/health")).read()
                    break
                except aiohttp.ClientConnectionError:
                    await asyncio.sleep(0.1)

            async def post(path, body, **headers):
                seen.clear()
                async with s.post(url + path, data=body, headers=headers) as r:
                    await r.read()
                    return r.status, list(seen)

            chat = "/v1/chat/completions?x=1"
            # A small body that unpacks to 300 MB is refused without unpacking it, with or without the key.
            bomb = gzip.compress(b"x" * (300 << 20))
            before = peak_mb(lb.pid)
            for headers in ({}, AUTH):
                assert await post(chat, bomb, **headers, **{"Content-Encoding": "gzip"}) == \
                    ((401 if key and not headers else 415), [])
            assert peak_mb(lb.pid) - before < 50, (before, peak_mb(lb.pid))
            for headers in ({}, {"Authorization": "Bearer wrong"}, {"Authorization": KEY}):
                got = await post(chat, b"{}", **headers)
                assert got == ((401, []) if key else (200, [(chat, headers.get("Authorization"), 2)])), got
            assert await post(chat, b"x" * (40 << 20), **AUTH) == (200, [(chat, AUTH["Authorization"], 40 << 20)])
            packed = gzip.compress(b"x" * (1 << 20))
            assert await post(chat, packed, **AUTH, **{"Content-Encoding": "gzip"}) == (415, [])
            assert (await post(chat, b"x" * (65 << 20), **AUTH)) == (413, [])
            twice = [*AUTH.items(), ("Content-Encoding", "identity"), ("Content-Encoding", "gzip")]
            seen.clear()
            async with s.post(url + chat, data=packed, headers=twice) as r:
                assert (r.status, seen) == (415, [])
            for path, method in (("/health", "POST"), (chat, "OPTIONS")):
                seen.clear()
                async with s.request(method, url + path, data=b"x" * 5000) as r:
                    assert (r.status, len(seen)) == ((413, 0) if key else (200, 1)), (path, r.status)
            assert (await s.options(url + chat)).status == 200
    finally:
        lb.terminate()
        lb.wait()
        await runner.cleanup()


for key in (KEY, None):
    asyncio.run(check(key))
print("ok")
