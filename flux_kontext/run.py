"""Single-writer, resumable FLUX.1 Kontext [dev] DreamBench++ experiment."""
import argparse
import hashlib
import json
import time
import urllib.request
import zipfile
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from statistics import mean

from freecus.evaluate import prepare, project_evaluator, validate
from freecus.manifest import load, sha256
from freecus.run import artifact_paths, complete, write_json

HERE = Path(__file__).resolve().parent
MANIFEST = HERE.parent / "freecus/manifests/dreambench_plus_project_seed42.jsonl"
DATA = HERE / "data"
CONFIG = json.loads((HERE / "config.json").read_text())
URL = "https://huggingface.co/datasets/yuangpeng/dreambench_plus/resolve/459b06499fad3dac842c4b1f7a053fb3328d91c7/data.zip"
ARCHIVE_SHA = "fabdaac1cbff6826c226e874902193ac7965e29b6c1644e983551c980ec82a33"


def provision():
    DATA.mkdir(exist_ok=True)
    archive = DATA / "data.zip"
    if not archive.exists():
        tmp = archive.with_suffix(".part")
        urllib.request.urlretrieve(URL, tmp)
        if sha256(tmp) != ARCHIVE_SHA:
            raise ValueError("Dataset download checksum mismatch")
        tmp.replace(archive)
    if sha256(archive) != ARCHIVE_SHA:
        raise ValueError("Dataset archive changed")
    with zipfile.ZipFile(archive) as z:
        for line in MANIFEST.read_text().splitlines():
            row = json.loads(line)
            path = (DATA / row["reference"]).resolve()
            if not path.is_relative_to(DATA) or path.exists():
                continue
            content = z.read("data/images/" + row["reference"].split("/images/")[1])
            if hashlib.sha256(content).hexdigest() != row["reference_sha256"]:
                raise ValueError(row["reference"])
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)


def plan_for(run):
    plan = prepare(MANIFEST, DATA, run, project_evaluator(), condition="flux_kontext")
    counts = Counter(r["row"]["reference_id"] for r in plan["records"])
    if len(counts) != 150 or set(counts.values()) != {9}:
        raise ValueError("Expected 150 references with nine prompts each")
    return plan


def generate(run, commit=lambda: None, shard=None):
    import torch
    from PIL import Image
    from diffusers import FluxKontextPipeline

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 CUDA required")
    rows = load(MANIFEST, DATA)
    if shard is not None:
        if "A100" not in torch.cuda.get_device_name() or torch.cuda.get_device_properties(0).total_memory < 75 * 2**30:
            raise RuntimeError("Expected an A100 80GB")
        rows = rows[shard::3]
        if len(rows) != 450:
            raise ValueError("Expected 450 cases per GPU")
    identity = dict(config=CONFIG, manifest_sha256=sha256(MANIFEST), code=sha256(__file__),
                    gpu="A100-80GB" if shard is not None else torch.cuda.get_device_name(), versions={k: version(k) for k in
                    ("torch", "diffusers", "transformers", "Pillow", "accelerate")})
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    marker = run / ("run.json" if shard is None else f"shard-{shard}.json")
    if marker.exists():
        previous = json.loads(marker.read_text())
        if previous["fingerprint"] != fingerprint:
            raise ValueError("Run configuration changed. Use a separate output directory.")
    elif shard is None and run.exists() and any(run.iterdir()):
        raise ValueError("Unknown output directory")
    else:
        write_json(marker, dict(**identity, fingerprint=fingerprint))
    pipe = None
    for i, row in enumerate(rows, 1):
        paths = artifact_paths(run, row)
        if complete(paths):
            meta = json.loads(paths["metadata"].read_text())
            if meta["fingerprint"] != fingerprint or meta["case_id"] != row["case_id"]:
                raise ValueError(row["case_id"])
            continue
        if pipe is None:
            pipe = FluxKontextPipeline.from_pretrained(
                CONFIG["model"], revision=CONFIG["revision"], torch_dtype=torch.bfloat16,
                use_safetensors=True).to("cuda")
            pipe.set_progress_bar_config(disable=True)
        with Image.open(DATA / row["reference"]) as ref:
            source = ref.convert("RGB")
        started = time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        image = pipe(image=source, prompt=row["prompt"], width=CONFIG["width"],
                     height=CONFIG["height"], guidance_scale=CONFIG["guidance"],
                     num_inference_steps=CONFIG["steps"],
                     generator=torch.Generator(device="cpu").manual_seed(row["seed"])).images[0]
        seconds = time.monotonic() - started
        if image.size != (CONFIG["width"], CONFIG["height"]):
            raise ValueError(image.size)
        for path in paths.values():
            path.parent.mkdir(parents=True, exist_ok=True)
        source.save(paths["src_image"])
        image.save(paths["tgt_image"])
        paths["text"].write_text(row["prompt"], encoding="utf-8")
        hashes = {k: sha256(paths[k]) for k in ("src_image", "tgt_image", "text")}
        write_json(paths["metadata"], dict(**row, fingerprint=fingerprint, seconds=seconds, generator_sha256=sha256(__file__), gpu=torch.cuda.get_device_name(),
                   peak_reserved_bytes=torch.cuda.max_memory_reserved(), artifact_sha256=hashes))
        print(i, row["case_id"], round(seconds, 2), flush=True)
        if i == 1 or i % 10 == 0:
            commit()
    commit()


def evaluate(run, plan):
    evaluator = project_evaluator()
    result = evaluator.evaluate(plan, run / "scores.json", "cuda", 32, validator=validate,
                                checkpoint=run / "checkpoint.json")
    summary = result["summary"]["dreambench_plus/flux_kontext"]
    summary["non_style_balanced"] = {
        m: mean(summary["by_class"][c]["subject_macro"][m] for c in ("animal", "human", "object"))
        for m in evaluator.METRICS}
    write_json(run / "summary.json", summary)
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "check", "generate", "validate", "evaluate"])
    parser.add_argument("--run", type=Path, default=HERE / "outputs/dbpp")
    args = parser.parse_args()
    if args.action == "prepare":
        provision()
    plan = plan_for(args.run)
    print(Counter(r["category"] for r in plan["records"]))
    print("Generated:", sum(Path(r["generated"]).is_file() for r in plan["records"]))
    if args.action == "generate":
        generate(args.run)
    elif args.action == "validate":
        validate(plan)
    elif args.action == "evaluate":
        evaluate(args.run, plan)


if __name__ == "__main__":
    main()
