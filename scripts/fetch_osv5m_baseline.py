"""Clone the OSV-5M baseline code (MIT) at a pinned commit into data/vendor/osv5m.

The baseline weights (osv5m/baseline on Hugging Face) are built from this
repo's classes through a Hydra config, so the code has to be importable.

Usage: uv run python scripts/fetch_osv5m_baseline.py
"""

import subprocess
from pathlib import Path

REPO = "https://github.com/gastruc/osv5m"
COMMIT = "4e6075387ecde4255410785ffb83830c9aa099f6"
DEST = Path(__file__).resolve().parents[1] / "data" / "vendor" / "osv5m"


def main() -> None:
    if not DEST.exists():
        DEST.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "-q", REPO, str(DEST)], check=True)
    subprocess.run(["git", "-C", str(DEST), "checkout", "-q", COMMIT], check=True)
    print("osv5m baseline code at", DEST, "commit", COMMIT[:10])


if __name__ == "__main__":
    main()
