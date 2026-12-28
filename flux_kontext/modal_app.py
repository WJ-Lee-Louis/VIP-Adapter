"""Deploy with modal deploy -m flux_kontext.modal_app and spawn workflow."""
from pathlib import Path

import modal

app = modal.App("vip-flux-kontext", include_source=False)
volume = modal.Volume.from_name("vip-kontext-dbpp-a100", create_if_missing=True)
run = Path("/store/dbpp")
base = Path(__file__).resolve().parent.parent
image = (modal.Image.debian_slim(python_version="3.11")
         .apt_install("git")
         .pip_install_from_requirements(str(base / "uno/requirements-eval.txt"))
         .pip_install(*[line for line in (base / "flux_kontext/requirements.txt").read_text().splitlines()
                        if line and not line.startswith("-r")])
         .env({"HF_HOME": "/store/hf", "TORCH_HOME": "/store/torch",
               "CLIP_DOWNLOAD_ROOT": "/store/clip"}))
for name in ("flux_kontext/__init__.py", "flux_kontext/collect.py", "flux_kontext/run.py", "flux_kontext/config.json",
             "flux_kontext/data/data.zip", "flux_kontext/modal_app.py",
             "freecus/__init__.py", "freecus/evaluate.py", "freecus/manifest.py", "freecus/run.py",
             "freecus/manifests/dreambench_plus_project_seed42.jsonl",
             "freecus/project_metrics/SOURCE.json", "freecus/project_metrics/benchmark_metrics.py",
             "flux_kontext/requirements.txt", "uno/requirements-eval.txt"):
    image = image.add_local_file(base / name, "/root/" + name)

secret = modal.Secret.from_name("dreamo-huggingface", required_keys=["HF_TOKEN"])


@app.function(image=image, secrets=[secret], volumes={"/store": volume}, timeout=3600, retries=1)
def cache():
    from huggingface_hub import snapshot_download
    from flux_kontext.run import CONFIG
    snapshot_download(CONFIG["model"], revision=CONFIG["revision"],
                      allow_patterns=["model_index.json", "scheduler/*", "tokenizer*/*",
                                      "text_encoder*/*", "transformer/*", "vae/*"])
    volume.commit()


@app.function(image=image, gpu="A100-80GB", volumes={"/store": volume}, timeout=43200,
              max_containers=3, scaledown_window=2, retries=1)
def generate_shard(index):
    import os
    os.environ["HF_HUB_OFFLINE"] = "1"
    from flux_kontext.run import provision, generate
    volume.reload()
    provision()
    generate(run, commit=volume.commit, shard=index)


@app.function(image=image, gpu="L4", volumes={"/store": volume}, timeout=5400,
              scaledown_window=2, retries=1)
def metrics():
    import shutil
    from concurrent.futures import ThreadPoolExecutor
    from tempfile import TemporaryDirectory
    from flux_kontext.run import provision, evaluate, plan_for
    from flux_kontext.collect import collect
    volume.reload()
    provision()
    with TemporaryDirectory() as tmp:
        local = Path(tmp)/"dbpp"
        local.mkdir()
        def copy(path):
            dest = local/path.relative_to(run)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, dest)
        files = [p for p in run.rglob("*") if p.suffix in (".png", ".json", ".txt")]
        with ThreadPoolExecutor(max_workers=24) as pool:
            list(pool.map(copy, files))
        evaluate(local, plan_for(local))
        report = Path(tmp)/"kontext1024-s42"
        collect(local, report)
        for name in ("scores.json", "summary.json"):
            shutil.copyfile(local/name, run/name)
        shutil.copytree(report, Path("/store/results/dreambench_plus")/report.name, dirs_exist_ok=True)
    volume.commit()


@app.function(image=image, volumes={"/store": volume}, timeout=86400, max_containers=1)
def workflow():
    import json
    import time
    from flux_kontext.run import write_json

    def status(stage, **details):
        volume.reload()
        count = sum(1 for _ in (run/"metadata").glob("*/*.json"))
        record = dict(stage=stage, generated=count, updated=time.time(), **details)
        write_json(Path("/store/status.json"), record)
        volume.commit()
        print(record, flush=True)
        return record

    volume.reload()
    if Path("/store/results/dreambench_plus/kontext1024-s42/metrics.json").exists():
        return status("complete")
    stage = "cache"
    try:
        status(stage)
        cache.remote()
        stage = "generate"
        if status(stage)["generated"] < 1350:
            calls = [generate_shard.spawn(i) for i in range(3)]
            for call in calls:
                call.get()
        volume.reload()
        markers = [json.loads((run/f"shard-{i}.json").read_text()) for i in range(3)]
        if len({m["fingerprint"] for m in markers}) != 1:
            raise ValueError("Shard settings differ")
        write_json(run/"run.json", markers[0])
        volume.commit()
        stage = "evaluate"
        if status(stage)["generated"] != 1350:
            raise ValueError("Incomplete run")
        metrics.remote()
        return status("complete")
    except Exception as exc:
        status("failed", step=stage, error=type(exc).__name__)
        raise
