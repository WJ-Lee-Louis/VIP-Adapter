"""Build overall and style-only subject macro tables from five completed runs."""

import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import benchmark_metrics as metrics  # noqa: E402


def load(scale):
    if scale in ("0.5", "0.6"):
        path = HERE / f"scale-{scale}-scores.json"
        condition = "baseline"
    elif scale == "0.7":
        path = ROOT / "outputs/benchmark_metrics_v1/summary.json"
        condition = "baseline"
    else:
        condition = f"baseline_{scale}"
        path = (
            ROOT / f"results/runpod/ablation_20261026/{condition}/metrics/scores.json"
        )
    data = json.loads(path.read_text())
    rows = [
        r
        for r in data["scores"]
        if r["benchmark"] == "dreambench_plus" and r["condition"] == condition
    ]
    assert len(rows) == len({r["case_id"] for r in rows}) == 1350
    return (
        rows,
        metrics.summarize(rows)["dreambench_plus/" + condition],
        path.relative_to(ROOT),
    )


def main():
    result = []
    keys = None
    for s in ["0.5", "0.6", "0.7", "0.8", "0.9"]:
        rows, summary, path = load(s)
        inputs = {
            (r["case_id"], r["reference_id"], r["target_prompt"], r["reference_sha256"])
            for r in rows
        }
        if keys is None:
            keys = inputs
        assert keys == inputs
        for subset, block in [
            ("overall", summary),
            ("style", summary["by_class"]["style"]),
        ]:
            result.append(
                dict(
                    scale=s,
                    subset=subset,
                    images=block["cases"],
                    subjects=block["subjects"],
                    **block["subject_macro"],
                    source=str(path),
                )
            )
    with (HERE / "scale_sweep.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(result[0]))
        w.writeheader()
        w.writerows(result)


if __name__ == "__main__":
    main()
