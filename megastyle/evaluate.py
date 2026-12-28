"""Score the completed MegaStyle images without loading FLUX."""

import json
import statistics
from pathlib import Path

import modal
from runtime import (
    MEGA,
    ORTH,
    OUT,
    SIG,
    SIZE,
    SUFFIX,
    base,
    cases,
    image,
    mounts,
    out,
    paths,
    valid,
)
from runtime import inputs as common_inputs


def inputs(env):
    return common_inputs(env).add_local_file(
        Path(__file__).with_name("runtime.py"), "/root/runtime.py"
    )


app = modal.App(f"megastyle-style-evaluation{SUFFIX}")
metric = (
    base.env({"DBPP_DUAL": "1"})
    .apt_install("git")
    .pip_install_from_requirements(ORTH / "requirements-benchmark-metrics.txt")
    .env({"TORCH_HOME": "/cache/eval-torch", "CLIP_DOWNLOAD_ROOT": "/cache/eval-clip"})
    .add_local_file(ORTH / "scripts/benchmark_metrics.py", "/root/benchmark_metrics.py")
)


def records():
    out.reload()
    records = []
    for x in cases():
        ref, p = paths(x)
        assert valid(x, p), p
        records.append(
            dict(
                condition="MegaStyle-FLUX",
                row=x["row"],
                reference=str(ref),
                reference_sha256=x["sha"],
                generated=str(p),
                category="style",
            )
        )
    return records


@app.function(
    image=inputs(metric), gpu="T4", volumes=mounts, timeout=1000, scaledown_window=2
)
def standard():
    import benchmark_metrics as m
    from PIL import Image

    def verify(plan, account):
        for r in plan["records"]:
            with Image.open(r["generated"]) as im:
                assert im.size == (SIZE, SIZE)
                im.verify()

    result = m.evaluate(
        dict(records=records()), OUT / "scores.json", "cuda", 32, validator=verify
    )
    out.commit()
    return result["summary"]


@app.function(
    image=inputs(image), gpu="T4", volumes=mounts, timeout=1000, scaledown_window=2
)
def style():
    import torch
    from PIL import Image
    from transformers import AutoProcessor, SiglipVisionModel

    pairs = records()
    model = SiglipVisionModel.from_pretrained(str(SIG)).eval().cuda()
    processor = AutoProcessor.from_pretrained(str(SIG))
    checkpoint = torch.load(
        MEGA / "megastyle_encoder.pth", map_location="cpu", weights_only=True
    )
    state = checkpoint.get("model", checkpoint)
    msg = model.load_state_dict(state, strict=False)
    print("Missing", msg.missing_keys[:4], "Unexpected", msg.unexpected_keys[:4])
    assert not msg.missing_keys

    @torch.inference_mode()
    def encode(path):
        pixels = processor(
            images=[Image.open(path).convert("RGB")], return_tensors="pt"
        )["pixel_values"].cuda()
        emb = model(pixel_values=pixels).pooler_output
        return (emb / emb.norm(p=2, dim=-1, keepdim=True)).cpu()

    features = {p: encode(p) for p in sorted({r["reference"] for r in pairs})}
    sims = {
        r["row"]["case_id"]: (features[r["reference"]] * encode(r["generated"]))
        .sum()
        .item()
        for r in pairs
    }
    assert all(-1.001 <= v <= 1.001 for v in sims.values())
    (OUT / "style.json").write_text(json.dumps(sims))
    out.commit()
    return statistics.mean(sims.values())


@app.local_entrypoint()
def main():
    a = standard.spawn()
    b = style.spawn()
    print(a.object_id, b.object_id, flush=True)
    print(a.get(), b.get())


@app.function(image=inputs(image), volumes=mounts, timeout=600, memory=8192)
def verify_style():
    import torch
    from transformers import AutoProcessor, SiglipVisionModel

    AutoProcessor.from_pretrained(str(SIG))
    with torch.device("meta"):
        model = SiglipVisionModel.from_pretrained(str(SIG), device_map="meta")
    ckpt = torch.load(
        MEGA / "megastyle_encoder.pth", map_location="meta", weights_only=True
    )
    state = ckpt.get("model", ckpt)
    print(len(state), list(state)[:3], len(set(model.state_dict()) - set(state)))
    print(len(cases()))
