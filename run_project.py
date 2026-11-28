"""One-command reproducible setup: generate data, train, analyse, error review, launch UI."""
import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _python_exe() -> str:
    venv_win = ROOT / ".venv" / "Scripts" / "python.exe"
    venv_nix = ROOT / ".venv" / "bin" / "python"
    for cand in (venv_win, venv_nix):
        if cand.exists():
            return str(cand)
    return sys.executable


PYTHON_EXE = _python_exe()


def run(args):
    subprocess.check_call([PYTHON_EXE, *args], cwd=ROOT)


def main():
    parser = argparse.ArgumentParser(description="Run CampusPe ML pipeline and launch Web UI.")
    parser.add_argument("--no-ui", action="store_true", help="Run pipeline and reports without launching the web UI.")
    parser.add_argument("--ui", choices=["web", "streamlit"], default="web", help="Choose UI server: 'web' (default, zero-chunk PDF UI) or 'streamlit'.")
    parser.add_argument("--port", type=int, default=8501, help="Port for the web UI server (default: 8501).")
    args = parser.parse_args()

    run(["-m", "src.generate_dataset"])
    run(["-m", "src.train"])
    run(["-m", "src.analysis"])
    run(["-m", "src.error_analysis"])

    if args.no_ui:
        print("\nTraining and reports complete.")
        return

    if args.ui == "streamlit":
        print(f"\nTraining and reports complete. Starting Streamlit on http://127.0.0.1:{args.port} ...")
        run(["-m", "streamlit", "run", "app.py", "--server.port", str(args.port)])
    else:
        print(f"\nTraining and reports complete. Starting CampusPe Web UI on http://127.0.0.1:{args.port} ...")
        run(["web_app.py", "--port", str(args.port)])


if __name__ == "__main__":
    main()
