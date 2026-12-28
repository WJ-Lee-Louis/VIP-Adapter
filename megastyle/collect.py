"""Download original PNGs and independently validate per-case scores."""

import csv
import json
import statistics
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image
from runtime import FLUX, MEGA, ORTH, ROOT, SIG, SIZE, SUFFIX, cases, out, params, sha

sys.path.insert(0, str(ORTH / "scripts"))
import benchmark_metrics as metrics

DEST = Path.home() / f"Downloads/MegaStyle-DreamBench++-style{SUFFIX}"
REPORT = ROOT / f"results_{SIZE}"


def get(name):
    return b"".join(out.read_file(name))


def download(name):
    p = DEST / name
    if not p.exists():
        tmp = p.with_suffix(".part")
        tmp.write_bytes(get(name))
        tmp.replace(p)
    with Image.open(p) as im:
        assert im.format == "PNG" and im.size == (SIZE, SIZE)
        im.verify()
    return sha(p)


def main():
    DEST.mkdir(exist_ok=True)
    REPORT.mkdir(exist_ok=True)
    files = {Path(f.path).name for f in out.iterdir("/") if f.path.endswith(".png")}
    expected = {x["row"]["case_id"]: x for x in cases()}
    assert files.issubset({k + ".png" for k in expected})
    with ThreadPoolExecutor(16) as pool:
        hashes = dict(zip(sorted(files), pool.map(download, sorted(files))))
    print("PNGs downloaded:", len(hashes), flush=True)
    if "--images-only" in sys.argv:
        return
    scores = json.loads(get("scores.json"))
    style = json.loads(get("style.json"))
    assert set(expected) == set(style) == {r["case_id"] for r in scores["scores"]}
    assert len(hashes) == len(scores["scores"]) == 180
    assert scores["protocol"] == metrics.PROTOCOL
    assert metrics.summarize(scores["scores"]) == scores["summary"]
    assert {p.name for p in DEST.glob("*.png")} == files
    rows = []
    for r in scores["scores"]:
        k = r["case_id"]
        x = expected[k]
        assert (
            r["reference_sha256"] == x["sha"]
            and r["generated_sha256"] == hashes[k + ".png"]
        )
        assert r["category"] == "style" and r["condition"] == "MegaStyle-FLUX"
        assert all(
            r[field] == x["row"][field]
            for field in ("reference_id", "target_prompt", "benchmark")
        )
        rows.append(
            dict(
                case_id=k,
                reference_id=r["reference_id"],
                **{m: r[m] for m in metrics.METRICS},
                style_score=style[k],
            )
        )
    keys = (*metrics.METRICS, "style_score")
    refs = sorted({r["reference_id"] for r in rows})
    grouped = [[r for r in rows if r["reference_id"] == ref] for ref in refs]
    assert len(refs) == 20 and all(len(g) == 9 for g in grouped)
    means = [
        dict(
            reference_id=g[0]["reference_id"],
            **{k: statistics.mean(r[k] for r in g) for k in keys},
        )
        for g in grouped
    ]
    summary = {k: statistics.mean(r[k] for r in means) for k in keys}
    for k in metrics.METRICS:
        assert (
            summary[k]
            == scores["summary"]["dreambench_plus/MegaStyle-FLUX"]["subject_macro"][k]
        )
    for name, table in [
        ("per_image", rows),
        ("per_reference", means),
        ("metrics", [summary]),
    ]:
        with (REPORT / (name + ".csv")).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(table[0]))
            w.writeheader()
            w.writerows(table)
    for name, data in [
        ("scores", scores),
        ("style", style),
        (
            "summary",
            dict(
                subject_macro=summary,
                subjects=20,
                cases=180,
                settings=params,
                lora_alpha=1,
                megastyle=MEGA.name,
                siglip=SIG.name,
                flux=FLUX.name,
                manifest_sha256=sha(ROOT / "manifest.json"),
            ),
        ),
    ]:
        (REPORT / (name + ".json")).write_text(
            json.dumps(data, indent=2, ensure_ascii=False) + "\n"
        )
    print(summary)


if __name__ == "__main__":
    main()
