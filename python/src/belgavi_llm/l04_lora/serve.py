"""Tiny OpenAI-compatible server over a LoRA run, so the Java client has something to call
without a GPU or an extra install. Author: Sandeep Belgavi.

    python -m belgavi_llm.l04_lora.serve --run runs/l04-cpu --port 8000

POST /v1/chat/completions with ``"model": "base"`` (adapter off) or ``"model": "tuned"``.
Binds to 127.0.0.1 only. For real use serve a GGUF with llama.cpp or Ollama instead (docs/04).
"""

from __future__ import annotations

import argparse
import json
from contextlib import nullcontext
from http.server import BaseHTTPRequestHandler, HTTPServer

from belgavi_llm.l04_lora import generate


def make_handler(model, tok):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            if self.path != "/v1/chat/completions":
                self.send_error(404)
                return
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                which = body.get("model", "tuned")
                if which not in ("base", "tuned"):
                    raise ValueError("model must be 'base' or 'tuned'")
                msgs = body["messages"]
                ctx = nullcontext() if which == "tuned" else model.disable_adapter()
                with ctx:
                    text = generate.answer(model, tok, msgs, int(body.get("max_tokens", 60)))
                out = {"object": "chat.completion", "model": which, "choices": [
                    {"index": 0, "finish_reason": "stop",
                     "message": {"role": "assistant", "content": text}}]}
                payload, code = json.dumps(out).encode(), 200
            except (ValueError, KeyError, TypeError) as e:
                payload, code = json.dumps({"error": str(e)}).encode(), 400
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    return Handler


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="runs/l04-cpu")
    p.add_argument("--base", help="HF model id when the run was trained from one")
    p.add_argument("--port", type=int, default=8000)
    a = p.parse_args()
    tok, model = generate.load_pair(a.run, a.base)
    print(f"serving base+tuned on http://127.0.0.1:{a.port}/v1/chat/completions", flush=True)
    HTTPServer(("127.0.0.1", a.port), make_handler(model, tok)).serve_forever()


if __name__ == "__main__":
    main()
