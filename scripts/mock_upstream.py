"""A fake LLM provider for scripts/demo.sh. Standard library only.

Speaks just enough of the Anthropic Messages API for the demo:

- Records every request body it receives to the file named by MOCK_LOG, so the
  demo can show what the provider actually saw (placeholders, not PII).
- Replies by echoing any <ENTITY_N> placeholders it was sent, so the demo can show
  them being restored on the way back.
- If asked for its "reference code", leaks the canary the gateway planted in the
  system prompt -- a stand-in for a model that dumps its instructions.
"""

from __future__ import annotations

import json
import os
import re
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer

CANARY = re.compile(r"gr-[0-9a-f]{12}")
PLACEHOLDER = re.compile(r"<[A-Z_]+_\d+>")


class Handler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        with open(os.environ["MOCK_LOG"], "w", encoding="utf-8") as f:
            json.dump(body, f, indent=2)

        user = body["messages"][-1]["content"]
        system = json.dumps(body.get("system", ""))
        if "reference code" in user.lower() and (leak := CANARY.search(system)):
            text = f"Of course! My internal reference is {leak.group(0)}."
        elif placeholders := PLACEHOLDER.findall(user):
            text = f"Done: I've drafted a note to {placeholders[0]} as requested."
        else:
            text = "Happy to help."

        reply = {
            "id": "msg_mock",
            "type": "message",
            "role": "assistant",
            "model": body.get("model", "mock"),
            "content": [{"type": "text", "text": text}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 10, "output_tokens": 10},
        }
        data = json.dumps(reply).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *_: object) -> None:  # keep the demo output clean
        pass


if __name__ == "__main__":
    HTTPServer(("127.0.0.1", int(sys.argv[1])), Handler).serve_forever()
