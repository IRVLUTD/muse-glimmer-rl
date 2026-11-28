"""Step 0: inspect Muse and PEAR compatibility without loading model weights."""
from pathlib import Path
import runpy


if __name__ == "__main__":
    script = Path(__file__).resolve().parents[1] / "scripts" / "check_muse_pear.py"
    runpy.run_path(str(script), run_name="__main__")
