"""Read progress or collect and independently check completed scale scores."""
import argparse
import json
from pathlib import Path
import sys
import modal
from dbpp_baseline import prepare, settings, root, write

sys.path.insert(0, str(Path(__file__).resolve().parent / "scripts"))
import benchmark_metrics as metrics

def collect(scale):
    prefix = root(scale).name
    volume = modal.Volume.from_name("instantx-dbpp-baseline-v1")
    def read(name):
        return json.loads(b"".join(volume.read_file(f"{prefix}/{name}.json")))
    lanes = []
    for i in range(3):
        try:
            lanes.append(read(f"lane-{i}"))
        except (FileNotFoundError, modal.exception.NotFoundError):
            pass
    print(lanes)
    if sum(lane["completed"] for lane in lanes) != 1350:
        return
    try:
        summary = read("summary")
    except (FileNotFoundError, modal.exception.NotFoundError):
        print("Waiting for metrics")
        return
    scores = read("scores")
    expected = {r["case_id"]:(r["reference_id"],r["target_prompt"],sha) for r,sha in prepare()}
    actual = {r["case_id"]:(r["reference_id"],r["target_prompt"],r["reference_sha256"]) for r in scores["scores"]}
    if (actual != expected or len(scores["scores"]) != 1350 or scores["protocol"] != metrics.PROTOCOL
            or summary["settings"] != settings(scale) or scores["summary"] != summary["summary"]
            or scores["summary"] != metrics.summarize(scores["scores"])):
        raise ValueError("Score validation failed")
    output = Path(__file__).resolve().parent / "outputs/dbpp_baseline" / prefix
    output.mkdir(parents=True, exist_ok=True)
    write(output/"scores.json", scores)
    write(output/"summary.json", summary)
    print(output, summary["summary"]["dreambench_plus/baseline"]["subject_macro"])

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scale", type=float, required=True)
    collect(parser.parse_args().scale)
