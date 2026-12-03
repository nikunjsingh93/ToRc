"""One-port front door for local models.

Listens on a single port, reads the "model" field of each OpenAI-style request,
starts that model's backend (a ToRc launcher .bat, or any command) if it is not
running, stops the other model first (RAM is shared), and proxies the request,
streaming included.

Config: models.json next to this file. Run: python router.py [--host H] [--port P]
Python standard library only.
"""
import argparse, atexit, http.client, json, os, subprocess, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
CFG = json.load(open(os.path.join(HERE, "models.json"), encoding="utf-8-sig"))
MODELS = {m["name"]: m for m in CFG["models"]}
ALIASES = {}
for m in CFG["models"]:
    for a in m.get("aliases", []):
        ALIASES[a] = m["name"]
DEFAULT = CFG.get("default", CFG["models"][0]["name"])
IDLE_MIN = float(CFG.get("idle_unload_minutes", 30))
READY_TIMEOUT = float(CFG.get("ready_timeout_seconds", 600))

cond = threading.Condition()
current = None        # name of the loaded model
proc = None           # Popen of the loaded model (None if adopted from outside)
active = 0            # requests in flight for the loaded model
last_used = time.time()
swapping = False


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def resolve(name):
    if not name:
        return DEFAULT
    if name in MODELS:
        return name
    if name in ALIASES:
        return ALIASES[name]
    low = name.lower()
    for k in list(MODELS) + list(ALIASES):
        if k.lower() == low:
            return k if k in MODELS else ALIASES[k]
    return None


def up(port):
    try:
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
        c.request("GET", "/v1/models")
        ok = c.getresponse().status == 200
        c.close()
        return ok
    except Exception:
        return False


def kill_tree(p):
    if p and p.poll() is None:
        subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            p.wait(10)
        except Exception:
            pass


def unload_locked():
    global current, proc
    if current:
        log("unloading", current)
        kill_tree(proc)
    current, proc = None, None


def start_backend(name):
    m = MODELS[name]
    port = m["port"]
    if up(port):
        log(name, "already running on port", port, "(not started by this router; adopting)")
        return None
    cmd = m["cmd"]
    log("starting", name, "->", cmd if isinstance(cmd, str) else " ".join(cmd))
    p = subprocess.Popen(cmd, shell=isinstance(cmd, str), stdin=subprocess.DEVNULL,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         creationflags=0x08000000)  # CREATE_NO_WINDOW
    t0 = time.time()
    while time.time() - t0 < READY_TIMEOUT:
        if p.poll() is not None and not up(port):
            raise RuntimeError(f"{name}: backend exited with code {p.returncode}")
        if up(port):
            log(name, f"ready in {time.time() - t0:.0f}s")
            return p
        time.sleep(1.5)
    kill_tree(p)
    raise RuntimeError(f"{name}: not ready after {READY_TIMEOUT:.0f}s")


def acquire(name):
    """Make `name` the loaded model and count one request against it."""
    global current, proc, active, swapping
    with cond:
        while True:
            if current == name and not swapping:
                active += 1
                return
            if swapping or (current and current != name and active > 0):
                cond.wait(1.0)          # another swap or other model busy: queue
                continue
            swapping = True
            break
    try:
        with cond:
            unload_locked()
        p = start_backend(name)
        with cond:
            current, proc = name, p
    finally:
        with cond:
            swapping = False
            cond.notify_all()
    with cond:
        active += 1


def release():
    global active, last_used
    with cond:
        active -= 1
        last_used = time.time()
        cond.notify_all()


def idle_watch():
    while True:
        time.sleep(30)
        if IDLE_MIN <= 0:
            continue
        with cond:
            if current and not swapping and active == 0 and proc is not None \
                    and time.time() - last_used > IDLE_MIN * 60:
                log(f"idle for {IDLE_MIN:g} min")
                unload_locked()


def with_reply_limit(path, body):
    """torc-server stops a reply at 4096 tokens when a request names no limit, which cuts a long file write off in the
    middle of its tool call. Ask for the configured limit instead; the server lowers it to the room left in context."""
    path = path.split("?")[0].rstrip("/")
    if path.endswith("/chat/completions") or path.endswith("/messages"):
        key, known = "max_tokens", ("max_tokens", "max_completion_tokens")
    elif path.endswith("/responses"):
        key, known = "max_output_tokens", ("max_output_tokens",)
    else:
        return body
    try:
        j = json.loads(body)
    except Exception:
        return body
    if not isinstance(j, dict) or any(j.get(k) is not None for k in known):
        return body
    j[key] = CFG.get("default_max_tokens", 131072)
    return json.dumps(j).encode()


def model_entry(name):
    """One /v1/models entry. What models.json says of a model is reported the way clients read it: "context" (the
    launcher's context argument, for the used and remaining window), "vision" and "reasoning_efforts"."""
    e = {"id": name, "object": "model", "owned_by": "local", "status": "loaded" if name == current else "unloaded"}
    ctx = MODELS[name].get("context")
    if ctx:
        e["context_window"] = ctx
        e["meta"] = {"n_ctx": ctx}
    if MODELS[name].get("vision"):  # the launcher loads a projector (TORC_MMPROJ)
        e["input_modalities"] = ["text", "image"]
    efforts = MODELS[name].get("reasoning_efforts")
    if efforts:
        e["supports_reasoning"] = True
        e["reasoning_effort_levels"] = efforts
    return e


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"   # body ends when the connection closes: streaming needs no chunking
    server_version = "one-port/1.0"

    def log_message(self, fmt, *a):
        pass

    def cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")

    def reply(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.cors()
        self.end_headers()
        self.wfile.write(b)

    def do_OPTIONS(self):
        self.send_response(204)
        self.cors()
        self.end_headers()

    def do_GET(self):
        path = self.path.split("?")[0]
        if path in ("/v1/models", "/models"):
            data = [model_entry(n) for n in MODELS]
            return self.reply(200, {"object": "list", "data": data})
        if path in ("/health", "/"):
            return self.reply(200, {"status": "ok", "loaded": current, "models": list(MODELS)})
        self.reply(404, {"error": {"message": "not found: " + path}})

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(n) if n else b""
        model = None
        try:
            model = json.loads(raw or b"{}").get("model")
        except Exception:
            pass
        name = resolve(model)
        if name is None:
            return self.reply(404, {"error": {"message": f"unknown model '{model}'. Available: {list(MODELS)}"}})
        try:
            acquire(name)
        except Exception as e:
            log("load failed:", e)
            return self.reply(503, {"error": {"message": str(e)}})
        try:
            body = raw
            if model != name and raw:       # alias -> the name the backend serves
                j = json.loads(raw)
                j["model"] = MODELS[name].get("backend_model", name)
                body = json.dumps(j).encode()
            elif raw and "backend_model" in MODELS[name]:
                j = json.loads(raw)
                j["model"] = MODELS[name]["backend_model"]
                body = json.dumps(j).encode()
            body = with_reply_limit(self.path, body)
            c = http.client.HTTPConnection("127.0.0.1", MODELS[name]["port"], timeout=3600)
            c.request("POST", self.path, body, {"Content-Type": "application/json",
                                                "Content-Length": str(len(body))})
            r = c.getresponse()
            self.send_response(r.status)
            for k, v in r.getheaders():
                if k.lower() in ("transfer-encoding", "content-length", "connection", "server", "date"):
                    continue
                self.send_header(k, v)
            self.cors()
            self.end_headers()
            while True:
                chunk = r.read1(65536) if hasattr(r, "read1") else r.read(65536)
                if not chunk:
                    break
                self.wfile.write(chunk)
                self.wfile.flush()
            c.close()
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as e:
            log("proxy error:", e)
            try:
                self.reply(502, {"error": {"message": str(e)}})
            except Exception:
                pass
        finally:
            release()


def die_together():
    """Put the router in a job that Windows ends when the router's process goes, however it goes (a closed window
    skips atexit). Every server it starts is born into the job, so none is left holding its port and RAM."""
    if os.name != "nt":
        return None
    import ctypes
    from ctypes import wintypes as w

    class Basic(ctypes.Structure):
        _fields_ = [("ProcessTime", ctypes.c_int64), ("JobTime", ctypes.c_int64), ("Flags", w.DWORD),
                    ("MinSet", ctypes.c_size_t), ("MaxSet", ctypes.c_size_t), ("Processes", w.DWORD),
                    ("Affinity", ctypes.c_size_t), ("Priority", w.DWORD), ("Scheduling", w.DWORD)]

    class Extended(ctypes.Structure):
        _fields_ = [("Basic", Basic), ("Io", ctypes.c_uint64 * 6), ("ProcessMemory", ctypes.c_size_t),
                    ("JobMemory", ctypes.c_size_t), ("PeakProcess", ctypes.c_size_t), ("PeakJob", ctypes.c_size_t)]

    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.CreateJobObjectW.restype = w.HANDLE
    k.CreateJobObjectW.argtypes = [ctypes.c_void_p, w.LPCWSTR]
    k.SetInformationJobObject.argtypes = [w.HANDLE, ctypes.c_int, ctypes.c_void_p, w.DWORD]
    k.AssignProcessToJobObject.argtypes = [w.HANDLE, w.HANDLE]
    k.GetCurrentProcess.restype = w.HANDLE
    job = k.CreateJobObjectW(None, None)
    info = Extended()
    info.Basic.Flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if not (job and k.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info))
            and k.AssignProcessToJobObject(job, k.GetCurrentProcess())):
        log("warning: servers may outlive this window (job object error", ctypes.get_last_error(), ")")
    return job  # the handle stays open for the router's whole life


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default=CFG.get("host", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=CFG.get("port", 8080))
    a = ap.parse_args()
    job = die_together()  # noqa: F841 (held until exit)
    atexit.register(lambda: kill_tree(proc))
    threading.Thread(target=idle_watch, daemon=True).start()
    srv = ThreadingHTTPServer((a.host, a.port), H)
    srv.daemon_threads = True
    log(f"one-port router on http://{a.host}:{a.port}/v1   models: {', '.join(MODELS)}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        with cond:
            unload_locked()


if __name__ == "__main__":
    main()
