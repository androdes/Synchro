"""Vérification du catalogue des capacités."""
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "tools"))
import capabilities


class TestCapabilities(unittest.TestCase):

    def test_generate_produces_markdown(self):
        content = capabilities.generate()
        self.assertIsInstance(content, str)
        self.assertGreater(len(content), 100)
        self.assertIn("## Commandes", content)
        self.assertIn("## API HTTP", content)
        self.assertIn("## Studio", content)

    def test_check_mode_passes(self):
        result = subprocess.run(
            [sys.executable, str(ROOT / "tools" / "capabilities.py"), "--check"],
            capture_output=True, text=True
        )
        self.assertEqual(result.returncode, 0,
                         f"capabilities.py --check échoué: {result.stderr or result.stdout}")

    def test_catalogue_file_exists(self):
        path = ROOT / "CAPABILITIES.md"
        self.assertTrue(path.is_file(), "CAPABILITIES.md absent — lancer python3 tools/capabilities.py")

    def test_no_private_paths_in_showcase_files(self):
        showcase = [
            ROOT / "studio_web" / "grand_public.js",
            ROOT / "studio_web" / "grand_public.css",
            ROOT / "README.md",
            ROOT / "install.sh",
            ROOT / "requirements.txt",
        ]
        for path in showcase:
            if not path.is_file():
                continue
            content = path.read_text()
            for forbidden in ("/run/media/", "/home/"):
                self.assertNotIn(forbidden, content,
                                 f"Chemin privé trouvé dans {path.name}: {forbidden}")


if __name__ == "__main__":
    unittest.main()