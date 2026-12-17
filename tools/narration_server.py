"""Local authenticated bridge to shell_v1_3's configured Agentic providers."""
import argparse
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from narration import MAX_REQUEST_BYTES, MAX_RESPONSE_BYTES


def create_handler(token, call_model):
    class Handler(BaseHTTPRequestHandler):
        timeout = 35

        def respond(self, status, data):
            body = json.dumps(data).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def authorize(self):
            if self.path != "/agentic":
                self.respond(404, {"error": "Route not found."})
                return False
            supplied = self.headers.get("Authorization", "").encode()
            if not hmac.compare_digest(supplied, f"Bearer {token}".encode()):
                self.respond(401, {"error": "Invalid access token."})
                return False
            return True

        def do_GET(self):
            if self.authorize():
                self.respond(200, {"connected": True})

        def do_POST(self):
            if not self.authorize():
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= MAX_REQUEST_BYTES:
                    raise ValueError()
                data = json.loads(self.rfile.read(length))
                if not isinstance(data, dict):
                    raise ValueError()
                prompt = data.get("prompt")
                instruction = data.get("system_instruction", "")
                schema = data.get("response_schema")
                fallback = data.get("allow_openai_fallback", True)
                if (
                    not isinstance(prompt, str) or not prompt.strip()
                    or not isinstance(instruction, str)
                    or schema is not None and not isinstance(schema, dict)
                    or type(fallback) is not bool
                ):
                    raise ValueError()
            except (OSError, ValueError):
                self.respond(400, {"error": "Invalid Agentic request."})
                return
            try:
                result = call_model(
                    prompt, system_instruction=instruction, response_schema=schema,
                    max_models=1, timeout_ms=12_000, allow_openai_fallback=fallback,
                )
                valid = isinstance(result, dict) and len(json.dumps(result).encode()) <= MAX_RESPONSE_BYTES
            except Exception:
                valid = False
            if not valid:
                self.respond(503, {"error": "No hosted model response."})
                return
            self.respond(200, result)
    return Handler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("shell", type=Path)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    token = os.environ.get("SRIYA_NARRATION_TOKEN", "")
    if len(token) < 24 or not token.isascii() or not token.isprintable():
        parser.error("Set SRIYA_NARRATION_TOKEN to a random token of at least 24 characters.")
    shell = args.shell.resolve()
    if not (shell / "portal" / "gemini_service.py").is_file():
        parser.error("Provide the shell_v1_3 source directory.")
    sys.path.insert(0, str(shell))
    from portal.gemini_service import call_gemini_json

    with ThreadingHTTPServer(("127.0.0.1", args.port), create_handler(token, call_gemini_json)) as server:
        print(f"Agentic bridge running on http://127.0.0.1:{args.port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
