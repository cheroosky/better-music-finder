"""A small page in the browser, served only to this computer."""

from __future__ import annotations

import json
import secrets
import tempfile
import threading
import webbrowser
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from .audio import AudioError, load_clip
from .cli import in_words
from .find import Finder
from .history import History
from .shazam import Shazam
from .sources import Listener, from_link, is_link, listen, names_playing

LARGEST = 300_000_000


class Job:
    """One search at a time, because lookups are limited."""

    def __init__(self, history: History | None = None) -> None:
        self.history = history or History()
        self.listener: Listener | None = None
        self.lock = threading.Lock()
        self.state: dict[str, Any] = {"busy": False, "step": "", "lines": [], "result": None}

    def start(self, get: Any) -> bool:
        with self.lock:
            if self.state["busy"]:
                return False
            self.state = {"busy": True, "step": "Starting", "lines": [], "result": None}
        threading.Thread(target=self._work, args=(get,), daemon=True).start()
        return True

    def keep_listening(self, on: bool) -> None:
        with self.lock:
            if self.listener and (not on or not self.listener.running):
                self.listener.close()
                self.listener = None
            if on and not self.listener:
                self.listener = Listener()

    def heard(self, say: Any) -> Any:
        """The last 15 seconds, at once when the app was already listening."""
        listener = self.listener
        if listener and listener.running and listener.seconds >= 8:
            return listener.last(15), names_playing()
        say("Recording for 15 seconds")
        return listen(15), names_playing()

    def say(self, text: str) -> None:
        self.state["step"] = text

    def _work(self, get: Any) -> None:
        lines, found = ["Something went wrong."], None
        try:
            clip, names = get(self.say)
            result = Finder(Shazam(self.say), self.say, history=self.history).find(clip, names)
            lines, found = in_words(result), asdict(result)
        except AudioError as problem:
            lines = [f"Sorry, {problem}"]
        except Exception as problem:
            lines = [f"Something went wrong: {type(problem).__name__}: {problem}"]
        finally:
            self.state = {"busy": False, "step": "", "lines": lines, "result": found}


def make_server(job: Job, port: int = 0) -> tuple[ThreadingHTTPServer, str]:
    key = secrets.token_urlsafe(16)
    page = (Path(__file__).parent / "page.html").read_text(encoding="utf-8")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args: Any) -> None: ...

        def _send(self, status: int, body: bytes, kind: str = "application/json") -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _allowed(self) -> bool:
            # Other websites can't read the key, so they can't start a recording.
            given = self.headers.get("X-Key", "").encode()
            if (self.headers.get("Host") == f"127.0.0.1:{self.server.server_port}"
                    and secrets.compare_digest(given, key.encode())):
                return True
            self._send(403, b"{}")
            return False

        def do_GET(self) -> None:
            if self.path == f"/{key}":
                self._send(200, page.replace("{{KEY}}", key).encode(), "text/html; charset=utf-8")
            elif self.path == "/state":
                if self._allowed():
                    ready = bool(job.listener and job.listener.running)
                    self._send(200, json.dumps({**job.state, "ready": ready}).encode())
            elif self.path == "/history":
                if self._allowed():
                    self._send(200, json.dumps(job.history.songs(50)).encode())
            else:
                self._send(404, b"{}")

        def do_POST(self) -> None:
            if not self._allowed():
                return
            try:
                size = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                size = -1
            if not 0 <= size <= LARGEST:
                self.close_connection = True
                return self._send(413, b"{}")
            body = self.rfile.read(size)
            if self.path == "/forget":
                job.history.clear()
                return self._send(200, b"{}")
            if self.path == "/wrong":
                job.history.wrong()
                return self._send(200, b"{}")
            if self.path == "/ready":
                try:
                    job.keep_listening(body == b"on")
                except AudioError as problem:
                    return self._send(500, json.dumps({"error": str(problem)}).encode())
                return self._send(200, b"{}")
            if self.path == "/listen":
                get = job.heard
            elif self.path == "/mic":
                def get(say: Any) -> Any:
                    say("Recording for 15 seconds")
                    return listen(15, microphone=True), []
            elif self.path == "/link" and is_link(link := body.decode(errors="replace").strip()):
                def get(say: Any) -> Any:
                    say("Opening the link")
                    return from_link(link)
            elif self.path == "/file" and body:
                def get(say: Any) -> Any:
                    with tempfile.NamedTemporaryFile(prefix="better-music-finder-") as file:
                        file.write(body)
                        file.flush()
                        return load_clip(file.name), []
            else:
                return self._send(400, b'{"error": "That is not a link or a file."}')
            self._send(200 if job.start(get) else 409, b"{}")

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    return server, f"http://127.0.0.1:{server.server_port}/{key}"


def run() -> int:
    job = Job()
    server, address = make_server(job)
    print(f"Better Music Finder is open at {address}\nPress Ctrl+C to close it.", flush=True)
    webbrowser.open(address)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        job.keep_listening(False)
    return 0
