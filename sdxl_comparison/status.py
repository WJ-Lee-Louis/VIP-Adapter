"""Read only progress JSON and call status. Never transfer generated images."""
import json
import os
from pathlib import Path
import subprocess
import sys


def status(run):
    import modal
    volume = modal.Volume.from_name("vip-dbpp-sdxl-v1")
    try:
        result = modal.FunctionCall.from_id(run["call"]).get(timeout=0)
    except TimeoutError:
        result = "running"
    except Exception as exc:
        result = str(exc)
    print(run["workspace"], run["app"], result, flush=True)
    for method in run["methods"]:
        try:
            files = volume.listdir(method)
        except (FileNotFoundError, modal.exception.NotFoundError):
            continue
        states = {}
        for f in files:
            if Path(f.path).match("lane-*.json"):
                state = json.loads(b"".join(volume.read_file(f.path)))
                states[state["lane"]] = state
        pilot = states.pop("pilot", None)
        print(method, "pilot", pilot, "full", sum(s["completed"] for s in states.values()),
              "scores", any(Path(f.path).name == "scores.json" for f in files), flush=True)


if __name__ == "__main__":
    runs = json.loads(Path(__file__).with_name("runs.json").read_text())
    if len(sys.argv) == 1:
        for scope, run in runs.items():
            env = dict(os.environ, MODAL_PROFILE=run["profile"])
            env.pop("MODAL_TOKEN_ID", None)
            env.pop("MODAL_TOKEN_SECRET", None)
            subprocess.run([sys.executable, __file__, scope], env=env, check=True)
    else:
        status(runs[sys.argv[1]])
