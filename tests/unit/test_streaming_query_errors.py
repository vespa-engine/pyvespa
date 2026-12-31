import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from requests.exceptions import HTTPError

from vespa.application import Vespa
from vespa.exceptions import VespaError


@pytest.fixture
def server():
    state = {"status": 200, "body": b'data: {"token": "hello"}\n\n'}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def handle_request(self):
            length = int(self.headers.get("Content-Length") or 0)
            if length:
                self.rfile.read(length)
            self.send_response(state["status"])
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(state["body"])))
            self.end_headers()
            self.wfile.write(state["body"])

        do_GET = handle_request
        do_POST = handle_request

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield Vespa(url="http://127.0.0.1", port=httpd.server_port), state
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join()


def test_streaming_query_returns_successful_lines(server):
    app, _ = server
    lines = list(
        app.query(body={"yql": "select * from sources * where true"}, streaming=True)
    )
    assert [line.strip() for line in lines if line.strip()] == [
        'data: {"token": "hello"}'
    ]


@pytest.mark.parametrize("status", [400, 500])
def test_streaming_query_raises_vespa_error(server, status):
    app, state = server
    errors = [{"code": 3, "summary": "Invalid query parameter", "message": "bad query"}]
    state["status"] = status
    state["body"] = json.dumps({"root": {"errors": errors}}).encode()
    with pytest.raises(VespaError) as exc:
        list(app.query(body={"yql": "bad"}, streaming=True))
    assert exc.value.args[0] == errors


def test_streaming_query_raises_http_error_for_text_response(server):
    app, state = server
    state["status"] = 503
    state["body"] = b"service unavailable"
    with app.syncio() as sync_app:
        with pytest.raises(HTTPError) as exc:
            list(
                sync_app.query(
                    body={"yql": "select * from sources * where true"}, streaming=True
                )
            )
    assert exc.value.response.status_code == 503
    assert "service unavailable" in str(exc.value)
