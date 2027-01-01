"""Run the same checks locally and on GitHub Actions."""
from pathlib import Path
import subprocess
import sys


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    for args in (
        ("pip", "check"),
        ("ruff", "check", "."),
        ("mypy",),
        ("coverage", "run", "-m", "unittest", "discover", "-v"),
        ("coverage", "report"),
    ):
        print(f"Running {' '.join(args)}", flush=True)
        result = subprocess.run([sys.executable, "-m", *args], cwd=root)
        if result.returncode:
            return result.returncode
    return 0


if __name__ == "__main__":
    sys.exit(main())
