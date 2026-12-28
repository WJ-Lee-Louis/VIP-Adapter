import hashlib
import json
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent
ORTH = ROOT.parent / "Orthogonalization-InstantX-IP-Adapter"
REFS = (
    ROOT.parent
    / "flux_kontext/data"
    / ORTH.name
    / "datasets/XVerseBench/dreambench_plus_raw/extracted/data/images/style"
)
cache = modal.Volume.from_name("freecus-method-comparison-models")
# Native resolution in Tencent's inference.py.
SIZE = 512
SUFFIX = f"-{SIZE}"
out = modal.Volume.from_name(f"megastyle-dbpp-style{SUFFIX}-v1", create_if_missing=True)
base = modal.Image.debian_slim(python_version="3.11")
image = (
    base.apt_install("git", "libgl1", "libglib2.0-0")
    .pip_install(
        "torch==2.7.1",
        "torchvision==0.22.1",
        "transformers==4.54.0",
        "huggingface_hub==0.34.3",
        "diffsynth==1.1.8",
        "modelscope==1.29.1",
        "peft==0.17.1",
        "accelerate==1.10.0",
        "numpy==1.26.4",
        "pillow==11.3.0",
        "protobuf==6.31.1",
        "safetensors==0.6.2",
        "sentencepiece==0.2.0",
        "einops==0.8.1",
        "opencv-python-headless==4.11.0.86",
        "scipy==1.15.3",
        "setuptools==75.8.0",
    )
    .env({"HF_HOME": "/cache/huggingface", "PYTHONUNBUFFERED": "1"})
    .add_local_file(ROOT / "upstream/flux_image_mega.py", "/root/flux_image_mega.py")
)
app = modal.App(f"megastyle-dbpp-style{SUFFIX}")


@app.function(image=image, timeout=600)
def check():
    from flux_image_mega import FluxImagePipeline, ModelConfig

    print(FluxImagePipeline.__name__, ModelConfig.__name__)


HUB = Path("/cache/huggingface/hub")
FLUX = (
    HUB
    / "models--black-forest-labs--FLUX.1-dev/snapshots/3de623fc3c33e44ffbe2bad470d0f45bccf2eb21"
)
MEGA = (
    HUB
    / "models--Gaojunyao--MegaStyle/snapshots/8ac053fb78602495e3a932789ccc6f5edbed943e"
)
SIG = (
    HUB
    / "models--google--siglip-so400m-patch14-384/snapshots/9fdffc58afc957d1a03a25b10dba0329ab15c2a3"
)
OUT = Path("/results")
params = dict(
    seed=42,
    height=SIZE,
    width=SIZE,
    embedded_guidance=3.5,
    num_inference_steps=30,
    enable_shift_rope=True,
)
mounts = {"/cache": cache, "/results": out}


def inputs(env):
    return env.add_local_dir(REFS, "/refs").add_local_file(
        ROOT / "manifest.json", "/root/manifest.json"
    )


def cases():
    records = json.loads((ROOT / "manifest.json").read_text())
    assert len(records) == len({x["row"]["case_id"] for x in records}) == 180
    for x in records:
        assert x["row"]["reference_id"].startswith("dreambench_plus/style/")
    return records


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def paths(x):
    row = x["row"]
    ref = Path("/refs") / Path(row["image_path"]).name
    assert sha(ref) == x["sha"]
    return ref, OUT / (row["case_id"] + ".png")


def valid(x, p):
    if not (p.exists() and p.with_suffix(".json").exists()):
        return False
    meta = json.loads(p.with_suffix(".json").read_text())
    assert meta["input"] == x and meta["settings"] == params and meta["sha"] == sha(p)
    return True


@app.function(
    image=inputs(image),
    volumes=mounts,
    gpu="H100",
    max_containers=9,
    timeout=1050,
    retries=0,
    scaledown_window=2,
)
def infer(lane):
    import torch
    from flux_image_mega import FluxImagePipeline, ModelConfig
    from PIL import Image

    out.reload()
    model = None
    start = time.monotonic()
    for i, x in enumerate(cases()[lane::9]):
        ref, p = paths(x)
        if valid(x, p):
            continue
        if model is None:
            model = FluxImagePipeline.from_pretrained(
                torch_dtype=torch.bfloat16,
                device=torch.device("cuda"),
                model_configs=[
                    ModelConfig(path=str(FLUX / f))
                    for f in (
                        "flux1-dev.safetensors",
                        "text_encoder/model.safetensors",
                        "text_encoder_2",
                        "ae.safetensors",
                    )
                ],
            )
            model.load_lora(
                model.dit, str(MEGA / "megastyle_flux.safetensors"), alpha=1
            )
        t = time.monotonic()
        style = Image.open(ref).convert("RGB").resize((SIZE, SIZE))
        result = model(
            prompt=x["row"]["target_prompt"],
            ipadapter_images=style,
            progress_bar_cmd=lambda v: v,
            **params,
        )
        assert result.size == (SIZE, SIZE) and any(
            a != b for a, b in result.getextrema()
        )
        result.save(p)
        meta = dict(input=x, settings=params, sha=sha(p), seconds=time.monotonic() - t)
        p.with_suffix(".json").write_text(json.dumps(meta))
        out.commit()
        print(
            lane, i + 1, p.name, meta["seconds"], time.monotonic() - start, flush=True
        )
    return 20


@app.function(image=base, volumes={"/results": out}, timeout=2000, retries=0)
def generate():
    pilot = infer.spawn(0)
    print("Pilot", pilot.object_id, flush=True)
    while True:
        out.reload()
        if (OUT / "160-00.json").exists():
            break
        try:
            pilot.get(timeout=5)
        except (TimeoutError, modal.exception.TimeoutError):
            continue
    jobs = [pilot] + [infer.spawn(lane) for lane in range(1, 9)]
    print("Lanes", [j.object_id for j in jobs], flush=True)
    return sum(j.get() for j in jobs)


@app.local_entrypoint()
def main():
    print("Submitted", generate.spawn().object_id, flush=True)
