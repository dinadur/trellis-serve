"""
The API key check: exl3xpu/require_key.py lets nothing but /health and preflight through without the key, and
serve.py passes it to vLLM whenever a key is set, without printing the key or putting it on the command line.

python3 tests/test_require_key.py      # needs only pyyaml: no GPU, vLLM or torch
"""
import asyncio, importlib.util, os, subprocess, sys, tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KEY = "test-key-1"
MODEL = os.path.join(ROOT, "models", "qwen3.8-27b-exl3-4.00bpw")


def load(name, *path):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, *path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


os.environ["VLLM_API_KEY"] = KEY
RequireKey = load("require_key", "exl3xpu", "require_key.py").RequireKey


def request(path, *auth, method="POST", kind="http"):
    """(reached the app, first message sent)"""
    reached, sent = [], []

    async def app(scope, receive, send):
        reached.append(scope["type"])

    async def send(m):
        sent.append(m)

    scope = {"type": kind, "path": path, "headers": [(b"host", b"x")] + [(b"authorization", a.encode()) for a in auth]}
    if kind == "http":
        scope["method"] = method
    asyncio.run(RequireKey(app)(scope, None, send))
    return bool(reached), sent[0] if sent else None


for path in ("/v1/chat/completions", "/invocations", "/tokenize", "/scale_elastic_ep", "/metrics", "/docs", "/",
             "/health/", "/health/../invocations", "//health", "/v1/health"):
    for auth in ((), ("Bearer wrong",), ("Bearer ",), (KEY,), (f"Basic {KEY}",), (f"Bearer {KEY} ",),
                 ("Bearer wrong", f"Bearer {KEY}")):
        ok, first = request(path, *auth)
        assert not ok and first["status"] == 401, (path, auth)
    assert request(path, f"Bearer {KEY}")[0] and request(path, f"bearer {KEY}")[0], path
assert request("/health", method="GET")[0]
assert request("/invocations", method="OPTIONS")[0]
for path in ("/v1/realtime", "/health"):
    ok, first = request(path, kind="websocket")
    assert not ok and first["type"] == "websocket.close", path
    assert request(path, f"Bearer {KEY}", kind="websocket")[0]
assert request("/", kind="lifespan")[0]

del os.environ["VLLM_API_KEY"]
try:
    RequireKey(None)
    raise AssertionError("started without a key")
except RuntimeError:
    pass


def serve(*args, **env):
    return subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "serve.py"), MODEL, *args, "--print"],
                          capture_output=True, text=True, env={**os.environ, **env})


with tempfile.NamedTemporaryFile("w", suffix=".key") as f:
    f.write(KEY + "\n")
    f.flush()
    keyed = ("--host", "0.0.0.0", "--api-key-file", f.name)
    for mode in ((), ("--dp",)):
        r = serve(*keyed, *mode)
        assert r.returncode == 0, r.stderr
        for line in r.stdout.splitlines():
            if "vllm serve" in line:
                assert "--middleware exl3xpu.require_key.RequireKey" in line, line
                assert "--allowed-media-domains none.invalid" in line and "VLLM_API_KEY='<api key>'" in line, line
        assert KEY not in r.stdout + r.stderr
    assert "none.invalid" not in serve(*keyed, "--", "--allowed-media-domains", "example.com").stdout
    for bad in (("--", "--api-key", "x"), ("--", "--api_key=x"), ("--set", "vllm.host=0.0.0.0"),
                ("--set", "vllm.api_key=x")):
        assert serve(*keyed, *bad).returncode, bad
r = serve(VLLM_API_KEY=KEY)
assert "--middleware" in r.stdout and KEY not in r.stdout
r = serve()
assert r.returncode == 0 and "--middleware" not in r.stdout and "none.invalid" not in r.stdout
# Without a key, no web page may call the API from a browser; with one, the key decides.
assert "--allowed-origins '[]'" in r.stdout
assert "'[]'" not in serve("--", "--allowed-origins", '["http://localhost:3000"]').stdout
assert "--allowed-origins" not in serve(VLLM_API_KEY=KEY).stdout
assert serve("--host", "0.0.0.0").returncode

serve_py = load("serve_py", "scripts", "serve.py")
assert serve_py.env_for({}, 0, KEY)["VLLM_API_KEY"] == KEY and "VLLM_API_KEY" not in serve_py.env_for({}, 0, None)
print("ok")
