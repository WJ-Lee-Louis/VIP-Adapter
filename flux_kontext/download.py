"""Download completed scores and verify the 1,350 original PNGs outside Git."""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image
from .run import DATA, MANIFEST, HERE, load, sha256, provision, project_evaluator
from .status import volume, read


def main():
    if read("status.json")["stage"] != "complete":
        raise RuntimeError("Remote scoring has not finished")
    provision()
    bundle = "results/dreambench_plus/kontext1024-s42"
    report = HERE/bundle
    report.mkdir(exist_ok=True, parents=True)
    destination = Path.home()/"Downloads/FLUX_Kontext_DreamBenchPlus"
    destination.mkdir(exist_ok=True, parents=True)
    result = read(bundle + "/metrics.json")
    evaluator = project_evaluator()
    rows = load(MANIFEST, DATA)
    scores = {s["case_id"]: s for s in result["scores"]}
    if (len(scores) != 1350 or len(result["scores"]) != 1350
            or result["protocol"] != evaluator.PROTOCOL
            or result["summary"] != evaluator.summarize(result["scores"])):
        raise ValueError("Score validation failed")

    def fetch(row):
        score = scores[row["case_id"]]
        if (score["reference_sha256"] != row["reference_sha256"]
                or score["target_prompt"] != row["prompt"]):
            raise ValueError(row["case_id"])
        target = destination/(row["case_id"]+".png")
        digest = score["generated_sha256"]
        if not target.exists():
            tmp = target.with_suffix(".png.part")
            tmp.write_bytes(b"".join(volume.read_file("dbpp/tgt_image/"+row["id"]+".png")))
            if sha256(tmp) != digest:
                raise ValueError(tmp)
            tmp.replace(target)
        if sha256(target) != digest:
            raise ValueError(f"Existing file differs: {target}")
        with Image.open(target) as im:
            if im.format != "PNG" or im.size != (1024, 1024):
                raise ValueError(target)
            im.load()

    with ThreadPoolExecutor(12) as pool:
        list(pool.map(fetch, rows))
    for name in ("bundle_index.json", "manifest.jsonl", "provenance.json",
                 "method_metrics.csv", "summary.json", "metrics.json"):
        data = b"".join(volume.read_file(bundle+"/"+name))
        path = report/name
        if path.exists() and path.read_bytes() != data:
            raise ValueError(f"Existing report differs: {path}")
        path.write_bytes(data)
    print("Verified 1,350 PNGs in", destination)


if __name__ == "__main__":
    main()
