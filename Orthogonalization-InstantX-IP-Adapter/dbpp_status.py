"""Check all submitted DreamBench++ scales and collect finished reports without starting GPUs."""
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
PROFILES = {0.6: "vip-kontext", 0.5: "method-comparison-dbpp"}

if __name__ == "__main__":
    failed = []
    for scale, profile in PROFILES.items():
        print(f"Scale {scale} ({profile})", flush=True)
        env = dict(os.environ, MODAL_PROFILE=profile)
        result = subprocess.run([sys.executable, str(HERE / "collect_dbpp_baseline.py"), "--scale", str(scale)], env=env)
        if result.returncode:
            failed.append(scale)
    if failed:
        raise SystemExit(f"Could not check scales {failed}")
