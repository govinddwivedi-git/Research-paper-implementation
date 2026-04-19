from __future__ import annotations

import cgi
import json
import mimetypes
from pathlib import Path
from typing import Iterable, Tuple
from wsgiref.simple_server import make_server

from paper_watermarking import load_demo_image, run_paper_benchmark, run_pipeline


ROOT = Path(__file__).resolve().parent
STATIC_DIR = ROOT / "static"
TEMPLATE_DIR = ROOT / "templates"
ASSET_DIR = ROOT / "assets"


def response(start_response, status: str, body: bytes, content_type: str = "text/plain; charset=utf-8") -> Iterable[bytes]:
    headers = [
        ("Content-Type", content_type),
        ("Content-Length", str(len(body))),
        ("Cache-Control", "no-store"),
    ]
    start_response(status, headers)
    return [body]


def serve_file(start_response, path: Path):
    if not path.exists() or not path.is_file():
        return response(start_response, "404 Not Found", b"Not found")
    content_type, _ = mimetypes.guess_type(path.name)
    if not content_type:
        content_type = "application/octet-stream"
    return response(start_response, "200 OK", path.read_bytes(), content_type)


def parse_form(environ) -> Tuple[bytes | None, str, str, float, int]:
    form = cgi.FieldStorage(fp=environ["wsgi.input"], environ=environ, keep_blank_values=True)
    file_item = form["image"] if "image" in form else None
    file_bytes = None
    if file_item is not None and getattr(file_item, "file", None):
        file_bytes = file_item.file.read() or None
    attack_type = form.getfirst("attack_type", "mean")
    tamper_mode = form.getfirst("tamper_mode", "mean_64")
    gamma = float(form.getfirst("gamma", "0.3"))
    location_percent = int(form.getfirst("tamper_percent", "15"))
    return file_bytes, attack_type, tamper_mode, gamma, location_percent


def application(environ, start_response):
    path = environ.get("PATH_INFO", "/")
    method = environ.get("REQUEST_METHOD", "GET").upper()

    if method == "GET" and path in ("/", "/index.html"):
        return serve_file(start_response, TEMPLATE_DIR / "index.html")

    if method == "GET" and path.startswith("/static/"):
        return serve_file(start_response, STATIC_DIR / path.replace("/static/", "", 1))

    if method == "GET" and path.startswith("/assets/"):
        return serve_file(start_response, ASSET_DIR / path.replace("/assets/", "", 1))

    if method == "POST" and path == "/api/run":
        try:
            file_bytes, attack_type, tamper_mode, gamma, location_percent = parse_form(environ)
            if file_bytes is None:
                payload = run_paper_benchmark(attack_type)
            else:
                image = load_demo_image(file_bytes)
                payload = run_pipeline(
                    image=image,
                    attack_type=attack_type,
                    tamper_mode=tamper_mode,
                    gamma=gamma,
                    location_percent=location_percent,
                )
            body = json.dumps(payload).encode("utf-8")
            return response(start_response, "200 OK", body, "application/json; charset=utf-8")
        except Exception as exc:  # noqa: BLE001
            body = json.dumps({"error": str(exc)}).encode("utf-8")
            return response(start_response, "500 Internal Server Error", body, "application/json; charset=utf-8")

    return response(start_response, "404 Not Found", b"Not found")


if __name__ == "__main__":
    host = "127.0.0.1"
    port = 8000
    print(f"Serving Self-Recovery Reversible Image Watermarking demo at http://{host}:{port}")
    with make_server(host, port, application) as server:
        server.serve_forever()
