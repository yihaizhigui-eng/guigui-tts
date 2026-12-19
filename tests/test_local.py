import sys
import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

from fastapi.testclient import TestClient
import main
import llm


class LocalStudio(unittest.TestCase):
    def test_workspace(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            cfg = base / "settings.json"
            with patch.object(main, "DATA", base), patch.object(llm, "CFG_PATH", cfg):
                client = TestClient(main.app)
                self.assertFalse(llm.configured())
                self.assertEqual(client.get("/").status_code, 200)
                self.assertFalse(client.get("/api/settings").json()["ready"])
                llm.save({"url":"http://127.0.0.1:9999/v1", "model":"demo", "enabled":True, "token":"local-demo-token"})
                self.assertTrue(llm.configured())
                self.assertEqual(client.get("/data/settings.json").status_code, 404)
                self.assertNotIn("local-demo-token", client.get("/api/settings").text)
                (base/"outputs").mkdir()
                (base/"outputs"/"test.wav").write_bytes(b"RIFF")
                self.assertEqual(client.get("/data/outputs/test.wav").content, b"RIFF")
                self.assertEqual(client.get("/data/outputs/test.json").status_code, 404)
                client.close()

    def test_protocols(self):
        for path, kind in [("/v1", "openai"), ("/v1/messages", "anthropic"), ("/v1beta/models", "gemini_list")]:
            resolved, protocol = llm.resolve("http://127.0.0.1:9999"+path)
            self.assertEqual(protocol, kind)
            self.assertTrue(resolved.startswith("http://127.0.0.1:9999/"))
