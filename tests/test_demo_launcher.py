"""Engine dispatch checks without loading weights or touching evaluation data."""
import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("demo_launcher", ROOT / "scripts/serve_backend.py")
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)


class DemoLauncherTests(unittest.TestCase):
    def test_default_selects_existing_mivolo_environment(self):
        with patch("sys.argv", ["serve_backend.py"]), patch.object(launcher.subprocess, "call", return_value=0) as run:
            self.assertEqual(launcher.main(), 0)
        command = run.call_args.args[0]
        self.assertEqual(Path(command[0]), ROOT / "artifacts/mivolo_pilot/environment/Scripts/python.exe")
        self.assertEqual(Path(command[1]), ROOT / "scripts/serve_public_mivolo_backend.py")
        self.assertEqual(run.call_args.kwargs["cwd"], ROOT)

    def test_backup_is_explicit_and_never_automatic(self):
        with patch("sys.argv", ["serve_backend.py", "--model", "coral", "--port", "8100"]), patch.object(launcher.Path, "is_file", return_value=True), patch.object(launcher.subprocess, "call", return_value=9) as run:
            self.assertEqual(launcher.main(), 9)
        command = run.call_args.args[0]
        self.assertEqual(Path(command[0]), ROOT / ".venv/Scripts/python.exe")
        self.assertEqual(Path(command[1]), ROOT / "scripts/serve_coral_backend.py")
        self.assertIn("8100", command)
        self.assertEqual(run.call_count, 1)


if __name__ == "__main__":
    unittest.main()
