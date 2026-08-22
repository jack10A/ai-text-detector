from __future__ import annotations

import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
BACKEND_DIR = PROJECT_ROOT / "backend"
HOST = "127.0.0.1"
PORT = 8001
BASE_URL = f"http://{HOST}:{PORT}"
UI_URL = f"{BASE_URL}/frontend/index.html"


def wait_for_server() -> bool:
    for _ in range(40):
        try:
            with urllib.request.urlopen(f"{BASE_URL}/health", timeout=1) as response:
                if response.status == 200:
                    return True
        except Exception:
            time.sleep(0.5)
    return False


def main() -> int:
    if not (BACKEND_DIR / "model.pkl").exists():
        print("Missing backend/model.pkl. Add the trained model before running the app.")
        return 1

    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "main:app",
            "--host",
            HOST,
            "--port",
            str(PORT),
        ],
        cwd=BACKEND_DIR,
    )

    if wait_for_server():
        print(f"Opening {UI_URL}")
        webbrowser.open(UI_URL)
        print("Press Ctrl+C to stop the server.")
    else:
        print("Server did not become ready in time.")
        process.terminate()
        return 1

    try:
        process.wait()
    except KeyboardInterrupt:
        process.terminate()
        process.wait(timeout=10)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
