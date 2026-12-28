"""Verify downloaded results before exporting only metrics for the repository."""
import argparse
import csv
import json
import shutil
from pathlib import Path

from .run import CONFIG, HERE, MANIFEST, plan_for, project_evaluator, validate, write_json


def collect(run, destination):
    plan = plan_for(run)
    validate(plan)
    settings = json.loads((run / "run.json").read_text())["config"]
    if any(settings.get(k) != v for k, v in CONFIG.items()):
        raise ValueError("Experiment configuration mismatch")
    evaluator = project_evaluator()
    path = run / "scores.json"
    result = json.loads(path.read_text())
    scores = evaluator.cached_scores(path, plan["records"], {})
    if len(scores) != 1350 or evaluator.summarize(scores) != result["summary"]:
        raise ValueError("Incomplete or inconsistent scores")
    summary = result["summary"]["dreambench_plus/flux_kontext"]
    groups = {"overall": summary, **summary["by_class"], "non_style": summary["non_style"]}
    destination.mkdir(parents=True, exist_ok=False)
    with (destination / "method_metrics.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["method", "benchmark", "group", "cases", "references", "resolution",
                         "selection", "status", "CLIP-I", "CLIP-T", "DINO-I"])
        for name, group in groups.items():
            values = group["subject_macro"]
            writer.writerow(["flux_kontext", "dreambench_plus", name, group["cases"],
                             group["subjects"], CONFIG["width"], "all", "evaluated",
                             values["CLIP-I"], values["CLIP-T"], values["DINO-I"]])
    info = json.loads((run / "run.json").read_text())
    digests = {score["case_id"]: score["generated_sha256"] for score in scores}
    members = {"tgt_image/" + r["freecus_id"] + ".png": {"sha256": digests[r["row"]["case_id"]]}
               for r in plan["records"]}
    write_json(destination / "bundle_index.json", dict(members=members, generation_resolution=[1024,1024],
               manifest_sha256=info["manifest_sha256"], generation_fingerprint=info["fingerprint"]))
    shutil.copyfile(MANIFEST, destination / "manifest.jsonl")
    write_json(destination / "provenance.json", info)
    write_json(destination / "metrics.json", result)
    shutil.copyfile(run / "summary.json", destination / "summary.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, default=HERE / "outputs/dbpp")
    parser.add_argument("--destination", type=Path, default=HERE / "results/dreambench_plus/kontext1024-s42")
    args = parser.parse_args()
    collect(args.run, args.destination)
