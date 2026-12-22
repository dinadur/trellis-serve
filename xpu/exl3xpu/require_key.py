"""
ASGI middleware that requires the API key on every path, for `vllm serve --middleware exl3xpu.require_key.RequireKey`
(serve.py adds it whenever a key is set).

vLLM's own --api-key check covers only paths under /v1, /v2 and /inference. Others reach the model or the server
without a key, among them /invocations (chat and completions), /tokenize, /scale_elastic_ep and /metrics.

The key comes from $VLLM_API_KEY, which vLLM's own check reads too, so it is not on the command line or in the log.
/health stays open for liveness checks, and so do CORS preflight (OPTIONS) requests, which cannot carry a key.
"""
import hashlib
import os
import secrets

OPEN_PATHS = ("/health",)


def _digest(key: bytes) -> bytes:
    return hashlib.sha256(key).digest()


class RequireKey:
    def __init__(self, app):
        key = os.environ.get("VLLM_API_KEY")
        if not key:
            raise RuntimeError("exl3xpu.require_key: VLLM_API_KEY is not set")
        self.app = app
        self.digest = _digest(key.encode())

    def allowed(self, scope) -> bool:
        if scope["type"] == "http" and (scope["method"] == "OPTIONS" or scope["path"] in OPEN_PATHS):
            return True
        # The first header, as vLLM's own check reads it.
        value = next((v for k, v in scope["headers"] if k == b"authorization"), b"")
        scheme, _, key = value.partition(b" ")
        return scheme.lower() == b"bearer" and secrets.compare_digest(_digest(key), self.digest)

    async def __call__(self, scope, receive, send):
        # Anything else, such as "lifespan", is not a request.
        if scope["type"] not in ("http", "websocket") or self.allowed(scope):
            await self.app(scope, receive, send)
        elif scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1008, "reason": "Unauthorized"})
        else:
            body = b'{"error":"Unauthorized"}'
            await send({"type": "http.response.start", "status": 401, "headers": [
                (b"content-type", b"application/json"), (b"content-length", str(len(body)).encode()),
                (b"www-authenticate", b"Bearer")]})
            await send({"type": "http.response.body", "body": body})
