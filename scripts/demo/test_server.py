"""Smoke tests for the demo server (app.py): static files and the JSON API.

Each test starts its own server on a free port, so the running demo is not touched.
Run: .venv-phase2/bin/python -m unittest scripts/demo/test_server.py
"""
import importlib.util
import re
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen
import http.client
import json
from unittest.mock import patch


# app.py is a script, not a package module, so load it from its file path.
spec = importlib.util.spec_from_file_location("demo_app", Path(__file__).with_name("app.py"))
demo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(demo)


class StaticRoutesTest(unittest.TestCase):
    """GET routes: the built page, its assets, and path-escape attempts."""

    def test_checked_in_build_loads_its_javascript_from_local_server(self):
        self.assertTrue((demo.DIST / "index.html").is_file(), "Build the React app with npm run build")
        server = ThreadingHTTPServer(("127.0.0.1", 0), demo.Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            base = f"http://127.0.0.1:{server.server_port}"
            with urlopen(base + "/") as response:
                html = response.read().decode("utf-8")
            script = re.search(r'src="(/assets/[^"]+\.js)"', html)
            self.assertIsNotNone(script)
            with urlopen(base + script.group(1)) as response:
                self.assertIn(b"react", response.read().lower())
        finally:
            server.shutdown()
            server.server_close()
            thread.join()

    def test_serves_bundled_index_asset_and_rejects_path_escape(self):
        with tempfile.TemporaryDirectory() as folder:
            dist = Path(folder)
            (dist / "assets").mkdir()
            (dist / "index.html").write_text("<div id='root'></div>")
            (dist / "assets" / "main.js").write_text("console.log('Konkani')")
            previous = demo.DIST
            demo.DIST = dist
            server = ThreadingHTTPServer(("127.0.0.1", 0), demo.Handler)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{server.server_port}"
            try:
                with urlopen(base + "/") as response:
                    self.assertIn(b"id='root'", response.read())
                    self.assertIn("text/html", response.headers["Content-Type"])
                with urlopen(base + "/assets/main.js") as response:
                    self.assertEqual(response.read(), b"console.log('Konkani')")
                    self.assertIn("javascript", response.headers["Content-Type"])
                with self.assertRaises(HTTPError) as missing:
                    urlopen(base + "/assets/%2e%2e/%2e%2e/app.py")
                self.assertEqual(missing.exception.code, 404)
                missing.exception.close()
            finally:
                server.shutdown()
                server.server_close()
                thread.join()
                demo.DIST = previous


class ApiRoutesTest(unittest.TestCase):
    """POST /api/<tool>: good requests, client errors (4xx) and server errors (5xx)."""

    def setUp(self):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), demo.Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()

    def post(self, name, body, ctype="application/json"):
        """Send a raw POST and return (status, parsed JSON); every reply must be JSON."""
        conn = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=10)
        headers = {"Content-Type": ctype} if ctype else {}
        conn.request("POST", "/api/" + name, body=body, headers=headers)
        response = conn.getresponse()
        data = response.read()
        conn.close()
        self.assertIn("application/json", response.getheader("Content-Type"))
        return response.status, json.loads(data)

    def test_valid_request_returns_json(self):
        status, data = self.post("segment", json.dumps({"text": "पयलें वाक्य. दुसरें वाक्य!"}))
        self.assertEqual(status, 200)
        self.assertEqual(len(data["sentences"]), 2)

    def test_client_mistakes_get_4xx_json_errors(self):
        self.assertEqual(self.post("nope", "{}")[0], 404)
        self.assertEqual(self.post("segment", "not json")[0], 400)
        self.assertEqual(self.post("segment", "[1]")[0], 400)
        self.assertEqual(self.post("segment", json.dumps({"text": 3}))[0], 400)
        self.assertEqual(self.post("segment", json.dumps({"txt": "x"}))[0], 400)
        status, data = self.post("segment", json.dumps({"text": "x", "bogus": 1}))
        self.assertEqual(status, 400)
        self.assertIn("bogus", data["error"])
        self.assertEqual(self.post("segment", json.dumps({"text": "x"}), ctype="text/plain")[0], 415)

    def test_oversized_body_is_refused_before_reading(self):
        conn = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=10)
        conn.putrequest("POST", "/api/segment")
        conn.putheader("Content-Type", "application/json")
        conn.putheader("Content-Length", str(demo.MAX_BODY + 1))
        conn.endheaders()                       # the body is never sent: the server must not wait for it
        response = conn.getresponse()
        self.assertEqual(response.status, 413)
        self.assertIn("error", json.loads(response.read()))
        conn.close()

    def test_internal_errors_do_not_leak_tracebacks(self):
        def boom(text):
            raise TypeError("secret internal detail")

        with patch.dict(demo.API, {"segment": boom}), self.assertLogs("konkani_demo", "ERROR"):
            status, data = self.post("segment", json.dumps({"text": "x"}))
        self.assertEqual(status, 500)
        self.assertNotIn("secret", data["error"])

    def test_missing_model_is_503(self):
        def missing(text):
            raise FileNotFoundError("model file missing")

        with patch.dict(demo.API, {"segment": missing}):
            self.assertEqual(self.post("segment", json.dumps({"text": "x"})), (503, {"error": "model file missing"}))

    def test_bad_static_paths_are_404_not_a_crash(self):
        base = f"http://127.0.0.1:{self.server.server_port}"
        for path in ["/assets/%00.js", "/assets/" + "a" * 5000, "/app.py", "/assets/../app.py"]:
            with self.assertRaises(HTTPError) as err:
                urlopen(base + path)
            self.assertEqual(err.exception.code, 404, path)
            err.exception.close()

    def test_missing_translation_toolkit_is_a_clear_503(self):
        import sys
        blocked = {"IndicTransToolkit": None, "IndicTransToolkit.processor": None}
        with patch.dict(sys.modules, blocked), patch.dict(demo._cache, {}, clear=True), \
                patch.dict(demo._failed, {}, clear=True):
            status, data = self.post("translate", json.dumps({"sentences": ["पावस पडलो."]}))
        self.assertEqual(status, 503)
        self.assertIn("English translation is not available on this install", data["error"])
        self.assertIn("IndicTransToolkit", data["error"])


if __name__ == "__main__":
    unittest.main()
