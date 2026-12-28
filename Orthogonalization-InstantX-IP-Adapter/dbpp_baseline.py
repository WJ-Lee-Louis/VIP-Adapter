"""Detached DreamBench++ baseline commands from this directory.

MODAL_PROFILE=vip-kontext modal run -d dbpp_baseline.py --scale 0.6
DBPP_DUAL=1 MODAL_PROFILE=method-comparison-dbpp modal run -d dbpp_baseline.py --both-scales
For a single recovery use --scale 0.5 or --scale 0.4 instead of --both-scales.
"""
import os
import hashlib
import json
from pathlib import Path
import time
import modal
from orthogonalization_instantx_ip_adapter.config import MODAL_PIP_PACKAGES

HERE = Path(__file__).resolve().parent
PACKAGE = "orthogonalization_instantx_ip_adapter"
REFS = HERE.parent / "flux_kontext/data" / HERE.name / "datasets/XVerseBench/dreambench_plus_raw/extracted/data/images"
OUT = modal.Volume.from_name("instantx-dbpp-baseline-v1", create_if_missing=True)
DUAL = os.environ.get("DBPP_DUAL") == "1"
CACHE = modal.Volume.from_name("freecus-method-comparison-models" if DUAL else "hf-model-cache")
SECRET = modal.Secret.from_name("dreamo-huggingface" if DUAL else "huggingface-secret")
app = modal.App("instantx-dbpp-dual" if DUAL else "instantx-dbpp-baseline")
base = modal.Image.debian_slim(python_version="3.11")
if DUAL:
    base = base.env({"DBPP_DUAL":"1"})
gen = (base.apt_install("git").pip_install(*MODAL_PIP_PACKAGES)
       .env({"HF_HOME": "/cache/huggingface", "HF_HUB_ENABLE_HF_TRANSFER": "1", "PYTHONUNBUFFERED":"1"}))
metric = (base.apt_install("git").pip_install_from_requirements(HERE / "requirements-benchmark-metrics.txt")
          .env({"TORCH_HOME":"/models/eval-torch" if DUAL else "/models/torch", "CLIP_DOWNLOAD_ROOT":"/models/eval-clip" if DUAL else "/models/clip"})
          .add_local_file(HERE / "scripts/benchmark_metrics.py", "/root/benchmark_metrics.py"))

def source(image):
    return image.add_local_dir(HERE / PACKAGE, "/root/" + PACKAGE)

def inputs(image):
    return source(image).add_local_dir(REFS, "/refs")

def digest(data):
    return hashlib.sha256(data).hexdigest()

def root(scale):
    if scale not in (0.4, 0.5, 0.6):
        raise ValueError(scale)
    return Path(f"/out/scale-{scale:.1f}")

def reference(row):
    return Path("/refs") / row["image_path"].split("/images/")[1]

def write(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False))
    tmp.replace(path)

def settings(scale):
    return dict(condition="baseline", ip_adapter_scale=scale, steps=24, seed=42,
                width=1024, height=1024, guidance_scale=3.5, gpu="A100-80GB")

def check(path, row, sha, scale):
    meta = json.loads(path.with_suffix(".json").read_text())
    diag = meta["diagnostics"]
    if (meta["row"] != row or meta["settings"] != settings(scale) or
        meta["reference_sha256"] != sha or digest(path.read_bytes()) != meta["png_sha256"]
        or diag["mask_single_text_rows"] or diag["orthogonalization"]["enabled"]
        or diag["generation"]["ip_adapter_scale"] != scale):
        raise ValueError(path)

@app.function(image=inputs(gen), gpu="A100-80GB", max_containers=6 if DUAL else 3, timeout=12000,
              scaledown_window=2, retries=0, secrets=[SECRET],
              volumes={"/out":OUT, "/cache":CACHE})
def generate(scale, lane, pairs):
    from orthogonalization_instantx_ip_adapter import inference
    OUT.reload()
    folder = root(scale) / "images"
    folder.mkdir(exist_ok=True, parents=True)
    start = time.monotonic()
    model = None
    for n, (row, sha) in enumerate(pairs, 1):
        path = folder / (row["case_id"] + ".png")
        if path.exists() and path.with_suffix(".json").exists():
            check(path, row, sha, scale)
        else:
            data = reference(row).read_bytes()
            if digest(data) != sha:
                raise ValueError(row["image_path"])
            if model is None:
                model = inference.load_ip_adapter_model()
                inference.load_ip_adapter_model = lambda: model
            t = time.monotonic()
            png, diag = inference.generate_png_bytes(
                prompt=row["target_prompt"], reference_image_url="", reference_image_bytes=data,
                ip_adapter_scale=scale, guidance_scale=3.5, num_inference_steps=24, seed=42,
                width=1024, height=1024, orthogonalization_mode="off", orthogonalization_strength=1.,
                object_prompt="", object_behavior_prompt="", object_background_prompt="",
                object_behavior_background_prompt="", remove_behavior=True, remove_background=True,
                include_interaction=False, restore_visual_norm=True, mask_single_text_rows=False)
            path.write_bytes(png)
            write(path.with_suffix(".json"), dict(row=row, reference_sha256=sha,
                  settings=settings(scale), diagnostics=diag, png_sha256=digest(png),
                  elapsed_seconds=time.monotonic()-t))
        if n == 1 or n % 10 == 0 or n == len(pairs):
            state = dict(lane=lane, completed=n, elapsed=time.monotonic()-start)
            write(root(scale) / f"lane-{lane}.json", state)
            OUT.commit()
            print(state, flush=True)
    return len(pairs)

@app.function(image=inputs(metric), gpu="T4", memory=8192, timeout=3600, scaledown_window=2,
              volumes={"/out":OUT, "/models":CACHE if DUAL else modal.Volume.from_name("orthogonalization-dreambench-metrics-v1-models")})
def score(scale, pairs):
    import benchmark_metrics as m
    from PIL import Image
    OUT.reload()
    folder = root(scale)
    records = []
    for row, sha in pairs:
        path = folder / "images" / (row["case_id"] + ".png")
        if digest(reference(row).read_bytes()) != sha:
            raise ValueError(row["case_id"])
        check(path, row, sha, scale)
        with Image.open(path) as img:
            if img.size != (1024,1024):
                raise ValueError(path)
            img.verify()
        records.append(dict(condition="baseline", row=row, reference=str(reference(row)),
                            reference_sha256=sha, generated=str(path), category=m.category(row)))
    def validate(plan, account):
        if len({r["row"]["case_id"] for r in plan["records"]}) != 1350:
            raise ValueError("Incomplete DreamBench++")
    result = m.evaluate(dict(records=records), folder/"scores.json", "cuda", 32,
                        checkpoint=folder/"checkpoint.json", validator=validate)
    summary = dict(settings=settings(scale), summary=result["summary"])
    write(folder/"summary.json", summary)
    OUT.commit()
    print(summary)
    return summary

@app.function(image=source(base), timeout=14400, retries=0)
def run(scale, pairs, metrics_only):
    if not metrics_only:
        jobs = [generate.spawn(scale, i, pairs[i::3]) for i in range(3)]
        print([j.object_id for j in jobs], flush=True)
        if sum(j.get() for j in jobs) != 1350:
            raise ValueError("Incomplete generation")
    return score.remote(scale, pairs)

def prepare():
    original = json.loads((HERE/"outputs/benchmark_metrics_v1/pairs.json").read_text())
    pairs = [(r["row"],r["reference_sha256"]) for r in original["records"]
             if r["condition"] == "baseline" and r["row"]["benchmark"] == "dreambench_plus"]
    if len(pairs)!=1350 or len({r["case_id"] for r,_ in pairs})!=1350:
        raise ValueError("Invalid manifest")
    for row, sha in pairs:
        if digest((REFS / reference(row).relative_to("/refs")).read_bytes()) != sha:
            raise ValueError(row["case_id"])
    return pairs

@app.function(image=source(gen), volumes={"/cache":CACHE}, secrets=[SECRET], timeout=1800, retries=0)
def stage():
    from orthogonalization_instantx_ip_adapter.model_loader import download_instantx_files, download_siglip_checkpoint
    print(download_instantx_files(), download_siglip_checkpoint(), flush=True)
    CACHE.commit()

@app.function(image=source(base), timeout=20000, retries=0)
def both(pairs):
    stage.remote()
    jobs = [run.spawn(scale, pairs, False) for scale in (0.5, 0.4)]
    print("SCALE CALLS", [j.object_id for j in jobs], flush=True)
    return [j.get() for j in jobs]

@app.local_entrypoint()
def main(scale: float=-1., metrics_only: bool=False, both_scales: bool=False):
    if both_scales:
        if not DUAL or scale != -1 or metrics_only:
            raise ValueError("Use DBPP_DUAL=1 with --both-scales alone")
        if os.environ.get("MODAL_PROFILE") != "method-comparison-dbpp":
            raise ValueError("Choose the louislee profile")
        job = both.spawn(prepare())
    else:
        root(scale)
        job = run.spawn(scale, prepare(), metrics_only)
    print("SUBMITTED", job.object_id, (0.5, 0.4) if both_scales else scale, flush=True)
