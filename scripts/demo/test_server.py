"""Smoke checks for the bundled React app's local HTTP routes."""
import importlib.util
import re
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import urlopen


spec = importlib.util.spec_from_file_location("demo_app", Path(__file__).with_name("app.py"))
demo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(demo)


class StaticRoutesTest(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
