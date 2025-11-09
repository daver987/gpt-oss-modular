import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
APP_SRC_DIR = ROOT_DIR / "apps" / "responses-api" / "src"
PACKAGES_DIR = ROOT_DIR / "packages"

for path in (ROOT_DIR, APP_SRC_DIR, PACKAGES_DIR):
    if path.exists() and str(path) not in sys.path:
        sys.path.insert(0, str(path))
