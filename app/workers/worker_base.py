# -*- coding: utf-8 -*-
"""龟龟TTS 引擎进程的公共小服务器（只用标准库，不依赖 fastapi）。

每个引擎（IndexTTS / Seed-VC）在自己的虚拟环境里跑一个这样的本地 HTTP 服务，
主程序通过 127.0.0.1 调用。一次只处理一个请求（显卡只有一块）。
"""
import json
import sys
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

_lock = threading.Lock()


def serve(port, routes):
    """routes: {"/path": callable(dict) -> dict}"""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):  # 安静一点
            pass

        def _send(self, code, obj):
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.startswith("/health"):
                self._send(200, {"ok": True})
            else:
                self._send(404, {"ok": False, "error": "not found"})

        def do_POST(self):
            fn = routes.get(self.path)
            if fn is None:
                self._send(404, {"ok": False, "error": "not found"})
                return
            try:
                n = int(self.headers.get("Content-Length") or 0)
                req = json.loads(self.rfile.read(n).decode("utf-8") or "{}")
            except Exception as e:
                self._send(400, {"ok": False, "error": "bad json: %s" % e})
                return
            with _lock:
                try:
                    res = fn(req) or {}
                    res.setdefault("ok", True)
                    self._send(200, res)
                except Exception as e:
                    traceback.print_exc()
                    sys.stdout.flush()
                    self._send(500, {"ok": False, "error": "%s: %s" % (type(e).__name__, e)})

    srv = ThreadingHTTPServer(("127.0.0.1", int(port)), Handler)
    print("@@READY port=%s" % port, flush=True)
    srv.serve_forever()
