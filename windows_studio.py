"""Install and start Studio on Windows without Bash or PowerShell scripts."""
import argparse
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
import venv
import webbrowser

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--install-only", action="store_true")
    parser.add_argument("--update", action="store_true")
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--port", type=int, default=7861)
    args = parser.parse_args()
    if sys.platform != "win32" or sys.version_info[:2] not in [(3, 11), (3, 12)] or sys.maxsize < 2**32:
        parser.error("Use Windows with Python 3.11 or 3.12 (64-bit).")
    if not 1 <= args.port <= 65535:
        parser.error("Invalid port")
    os.chdir(ROOT)
    os.environ.update(PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    python = ROOT / "venv/Scripts/python.exe"
    if not python.exists():
        venv.create(ROOT / "venv", with_pip=True)
    marker = ROOT / "venv/.synchro-device"
    device = args.device
    if device == "auto":
        device = marker.read_text().strip() if marker.exists() else ("cuda" if shutil.which("nvidia-smi") else "cpu")
    if device not in ("cpu", "cuda"):
        parser.error("Invalid device. Choose --device cpu or --device cuda")
    if args.update or not marker.exists() or marker.read_text().strip() != device or marker.stat().st_mtime < Path("requirements.txt").stat().st_mtime:
        marker.unlink(missing_ok=True)
        pip = [python, "-m", "pip", "install"]
        index = "cu126" if device == "cuda" else "cpu"
        subprocess.run(pip + ["--upgrade", "pip"], check=True)
        subprocess.run(pip + ["--upgrade", "--force-reinstall", "--no-deps", "torch", "--index-url",
                              "https://download.pytorch.org/whl/" + index], check=True)
        subprocess.run(pip + ["torch", "-r", "requirements.txt"], check=True)
        subprocess.run([python, "-m", "pip", "check"], check=True)
        subprocess.run([python, "-c", "import studio, torch, psutil"], check=True)
        marker.write_text(device)
    if device == "cuda":
        subprocess.run([python, "-c", "import torch; torch.ones(1, device='cuda').add_(1); print(torch.cuda.get_device_name())"], check=True)
    if args.install_only:
        return
    address = ("127.0.0.1", args.port)
    with socket.socket() as sock:
        try:
            sock.bind(address)
        except OSError:
            parser.error("Port unavailable. Try Synchro.cmd --port 7865 or another free port.")
    url = f"http://127.0.0.1:{args.port}/"
    print(url, flush=True)
    child = subprocess.Popen([python, "app.py", "studio", "--port", str(args.port)])
    try:
        if not args.no_browser:
            for _ in range(240):
                if child.poll() is not None:
                    break
                try:
                    with socket.create_connection(address, timeout=.25):
                        webbrowser.open(url)
                    break
                except OSError:
                    time.sleep(.25)
        return child.wait()
    except KeyboardInterrupt:
        return child.wait()


if __name__ == "__main__":
    sys.exit(main())
