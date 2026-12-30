"""DreamBench++ SDXL comparisons. See README.md for budget and commands."""
import hashlib
import json
import os
from pathlib import Path
import statistics
import time

import modal

ROOT = Path(__file__).resolve().parent.parent
HERE = ROOT / "Orthogonalization-InstantX-IP-Adapter"
REFS = HERE.parent / "flux_kontext/data" / HERE.name / "datasets/XVerseBench/dreambench_plus_raw/extracted/data/images"
REPOS = {
    "InstantStyle": ("instantX-research", "6b40588e263c958653353ec24eb7eb990cfa3da7"),
    "MaskST": ("LinLLLL", "2674b3c27a75ef632606b6799d0b211d445027fc"),
    "Conceptrol": ("QY-H00", "5a639814e83c87af1d8730c160ca05c1af4a0aeb"),
}
SDXL = "stabilityai/stable-diffusion-xl-base-1.0"
IPA = "h94/IP-Adapter"
TOKENIZER = "openai/clip-vit-base-patch32"
REVISIONS = {
    SDXL: "462165984030d82259a11f4367a4eed129e94a7b",
    IPA: "018e402774aeeddd60609b4ecdb7e298259dc729",
    TOKENIZER: "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268",
}
STYLE = ("ip-style", "instantstyle", "maskst")
METHODS = STYLE + ("ip-plus", "conceptrol")
CONTENT = "person, animal, plant, or object in the foreground"
RATE = .000206 + 2 * .0000131 + 16 * .00000222
RESERVE = 2.0
LANES = 3
PILOT = 3


def settings(method):
    if method not in METHODS:
        raise ValueError(method)
    style = method in STYLE
    repo = ("MaskST" if method == "maskst" else "InstantStyle") if style else "Conceptrol"
    cfg = dict(method=method, condition="baseline", repo=repo, commit=REPOS[repo][1],
               base=SDXL, revisions=REVISIONS, seed=42, width=1024, height=1024, gpu="L4",
               steps=30 if style else 50, ip_adapter_scale=.6 if method == "ip-plus" else 1.,
               guidance_scale=7.5 if method == "maskst" else 5. if style else 6.)
    if style:
        cfg.update(target_blocks=["block" if method == "ip-style" else "up_blocks.0.attentions.1"],
                   negative_prompt="text, watermark, lowres, low quality, worst quality, deformed, glitch, low contrast, noisy, saturation, blurry")
        if method == "maskst":
            cfg.update(content=CONTENT, theta=.8, less_condition=True, neg_content_scale=1.)
    else:
        cfg.update(num_tokens=16, control_guidance_start=.2 if method == "conceptrol" else 0.,
                   negative_prompt="deformed, ugly, wrong proportion, low res, bad anatomy, worst quality, low quality")
        if method == "conceptrol":
            cfg.update(global_masking=True)
    return cfg


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reference(row, base=Path("/refs")):
    return base / row["image_path"].split("/images/")[1]


def prepare():
    for repo, (_, commit) in REPOS.items():
        folder = ROOT / repo.lower()
        lock = json.loads((folder / "UPSTREAM.json").read_text())
        configs = json.loads((folder / "config.json").read_text())
        if lock["commit"] != commit or configs != {m: settings(m) for m in METHODS if settings(m)["repo"] == repo}:
            raise ValueError(f"Method configuration mismatch: {repo}")
    records = HERE / "datasets/caption_monitoring/module_a_v1/records"
    refs = {}
    for path in records.glob("dreambench_plus__*.json"):
        r = json.loads(path.read_text())
        if (r["id"] in refs or len(r["target_prompts"]) != 9 or
                digest(reference(r, REFS)) != r["image_sha256"]):
            raise ValueError(path)
        refs[r["id"]] = r
    original = json.loads((HERE / "outputs/benchmark_metrics_v1/pairs.json").read_text())
    cases = {}
    for entry in original["records"]:
        row = entry["row"]
        if entry["condition"] != "baseline" or row["benchmark"] != "dreambench_plus":
            continue
        key = row["case_id"]
        r = refs[row["reference_id"]]
        idx = int(key.split("-")[1])
        if (key in cases or entry["reference_sha256"] != r["image_sha256"] or
                any(row[k] != r[k] for k in ("image_path", "identity_term")) or
                row["target_prompt"] != r["target_prompts"][idx] or
                (r["category"] == "style") != (int(key.split("-")[0]) >= 160)):
            raise ValueError(key)
        cases[key] = (row, r["image_sha256"])
    if (len(refs) != 150 or set(cases) != {f"{i:03}-{j:02}" for i in range(30, 180) for j in range(9)}
            or len({(r["reference_id"], r["case_id"][-2:]) for r, _ in cases.values()}) != 1350):
        raise ValueError("Incomplete DreamBench++")
    return [cases[k] for k in sorted(cases)]


def span(tokenizer, row):
    # Same endpoints and BOS offset as Conceptrol.load_textual_concept.
    tokens = tokenizer.tokenize(row["target_prompt"])
    label = tokenizer.tokenize(row["identity_term"])
    start, end = tokens.index(label[0]), tokens.index(label[-1]) + 1
    if tokens[start:end] != label or end > 75:
        raise ValueError(f"Invalid Conceptrol span {row['case_id']}")
    return [start + 1, end + 1]


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2))
    tmp.replace(path)


def check(path, row, sha, cfg):
    from PIL import Image
    meta = json.loads(path.with_suffix(".json").read_text())
    if (meta["row"] != row or meta["settings"] != cfg or meta["reference_sha256"] != sha
            or digest(path) != meta["png_sha256"]):
        raise ValueError(path)
    with Image.open(path) as im:
        if im.size != (1024, 1024) or im.format != "PNG":
            raise ValueError(path)
        im.verify()
    return meta


app = modal.App("vip-dbpp-sdxl")
out = modal.Volume.from_name("vip-dbpp-sdxl-v1", create_if_missing=True)
cache = modal.Volume.from_name("vip-dbpp-sdxl-models-v1", create_if_missing=True)
base = modal.Image.debian_slim(python_version="3.11")
hf = base.pip_install("transformers==4.42.4", "huggingface-hub==0.25.2", "ftfy==6.3.1",
                      "numpy==1.26.4").env({"HF_HOME": "/cache/hf"})
commands = [
    f"git init /opt/{repo} && cd /opt/{repo} && git fetch --depth=1 https://github.com/{owner}/{repo}.git {rev} "
    f"&& test $(git rev-parse FETCH_HEAD) = {rev} && git checkout FETCH_HEAD -- ip_adapter"
    for repo, (owner, rev) in REPOS.items()
]
gen = (hf.apt_install("git").pip_install("torch==2.0.1", "torchvision==0.15.2", "diffusers==0.29.1",
       "accelerate==0.21.0", "einops==0.7.0", "scikit-learn==1.5.2", "pillow==11.3.0")
       .run_commands(*commands).env({"PYTHONPATH": "/opt", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"})
       .add_local_dir(REFS, "/refs"))
metric = (base.apt_install("git").pip_install_from_requirements(HERE / "requirements-benchmark-metrics.txt")
          .env({"TORCH_HOME": "/cache/torch", "CLIP_DOWNLOAD_ROOT": "/cache/clip"})
          .add_local_file(HERE / "scripts/benchmark_metrics.py", "/root/benchmark_metrics.py")
          .add_local_dir(REFS, "/refs"))
csd = (base.apt_install("curl").pip_install("torch==2.8.0", "numpy==2.2.6", "pillow==11.3.0")
       .add_local_file(HERE.parent / "csd_eval/evaluate.py", "/root/style_eval.py")
       .add_local_dir(REFS, "/refs"))
volumes = {"/out": out, "/cache": cache}


def snapshot(repo):
    return Path("/cache/hf/hub") / ("models--" + repo.replace("/", "--")) / "snapshots" / REVISIONS[repo]


@app.function(image=hf, volumes={"/cache": cache}, timeout=2400, retries=0)
def stage(pairs, scope):
    from huggingface_hub import snapshot_download
    from transformers import CLIPTokenizer
    files = {
        TOKENIZER: ["*.json", "merges.txt"],
        IPA: ["models/image_encoder/config.json", "models/image_encoder/model.safetensors",
              "sdxl_models/image_encoder/config.json", "sdxl_models/image_encoder/model.safetensors",
              "sdxl_models/ip-adapter_sdxl.bin", "sdxl_models/ip-adapter-plus_sdxl_vit-h.bin"],
        SDXL: ["model_index.json", "scheduler/*.json", "tokenizer*/*", "text_encoder*/config.json",
               "text_encoder*/model.safetensors", "unet/config.json", "vae/config.json",
               "unet/diffusion_pytorch_model.safetensors", "vae/diffusion_pytorch_model.safetensors"],
    }
    if scope == "style":
        del files[TOKENIZER]
        files[IPA] = [f for f in files[IPA] if f.startswith("sdxl_models/") and "plus" not in f]
    elif scope in ("subject", "conceptrol", "ip-plus"):
        files[IPA] = [f for f in files[IPA] if f.startswith("models/") or "plus" in f]
    for repo, patterns in files.items():
        print("Staging", repo, flush=True)
        path = Path(snapshot_download(repo, revision=REVISIONS[repo], allow_patterns=patterns))
        if path != snapshot(repo):
            raise ValueError(path)
        # Conceptrol internally loads IPA and CLIP by repo id. Pin the offline main refs.
        ref = path.parents[1] / "refs/main"
        ref.parent.mkdir(exist_ok=True)
        ref.write_text(REVISIONS[repo])
        if repo == TOKENIZER:
            tokenizer = CLIPTokenizer.from_pretrained(path)
            for row, _ in pairs[:1170]:
                span(tokenizer, row)
    cache.commit()


def load_model(cfg):
    import torch
    from diffusers import StableDiffusionXLPipeline
    method = cfg["method"]
    ipa = snapshot(IPA)
    if method in STYLE:
        if method == "maskst":
            from MaskST.ip_adapter import AutoIPAdapterZSXL as Adapter
        else:
            from InstantStyle.ip_adapter import IPAdapterXL as Adapter
        pipe = StableDiffusionXLPipeline.from_pretrained(str(snapshot(SDXL)), torch_dtype=torch.float16,
                                                         add_watermarker=False)
        pipe.enable_vae_tiling()
        return Adapter(pipe, str(ipa / "sdxl_models/image_encoder"), str(ipa / "sdxl_models/ip-adapter_sdxl.bin"),
                       "cuda", target_blocks=cfg["target_blocks"])
    from Conceptrol.ip_adapter import ConceptrolIPAdapterPlusXL, IPAdapterPlusXL
    from Conceptrol.ip_adapter.custom_pipelines import StableDiffusionXLCustomPipeline
    pipe = StableDiffusionXLCustomPipeline.from_pretrained(str(snapshot(SDXL)), torch_dtype=torch.float16,
                                                          feature_extractor=None)
    adapter = ConceptrolIPAdapterPlusXL if method == "conceptrol" else IPAdapterPlusXL
    return adapter(pipe, str(ipa / "models/image_encoder"), str(ipa / "sdxl_models/ip-adapter-plus_sdxl_vit-h.bin"),
                   "cuda", num_tokens=cfg["num_tokens"], **({"global_masking": True} if method == "conceptrol" else {}))


def render(model, cfg, row, image):
    method = cfg["method"]
    args = dict(prompt=row["target_prompt"], negative_prompt=cfg["negative_prompt"], seed=42,
                num_samples=1, num_inference_steps=cfg["steps"], scale=cfg["ip_adapter_scale"],
                width=1024, height=1024)
    diag = {}
    if method in STYLE:
        args.update(pil_image=image, guidance_scale=cfg["guidance_scale"])
        if method == "maskst":
            # ZSXL uses neg_content_name via pipe.encode_prompt. The external embedding is unused.
            args.update(pil_image=[image.resize((256, 256))], neg_content_name=[cfg["content"]],
                        neg_content_scale=cfg["neg_content_scale"], less_condition=cfg["less_condition"],
                        theta=cfg["theta"])
    else:
        args.update(pil_images=[image], control_guidance_start=cfg["control_guidance_start"])
        if method == "conceptrol":
            diag["token_span"] = span(model.tokenizer, row)
            args["subjects"] = [row["identity_term"]]
    return model.generate(**args)[0], diag


@app.function(image=gen, gpu="L4", cpu=2, memory=16384, max_containers=LANES,
              timeout=21600, scaledown_window=2, retries=0, volumes=volumes)
def generate(method, lane, pairs, seconds):
    import gc
    import torch
    from PIL import Image
    start = time.monotonic()
    out.reload()
    cache.reload()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    cfg = settings(method)
    folder = Path("/out") / method / "images"
    folder.mkdir(parents=True, exist_ok=True)
    model = None
    times = []
    for n, (row, sha) in enumerate(pairs, 1):
        path = folder / (row["case_id"] + ".png")
        if path.exists() and path.with_suffix(".json").exists():
            meta = check(path, row, sha, cfg)
        else:
            if time.monotonic() - start >= seconds:
                out.commit()
                raise RuntimeError(f"Time budget reached: {method} lane {lane}")
            if digest(reference(row)) != sha:
                raise ValueError(row["case_id"])
            if model is None:
                model = load_model(cfg)
                model.pipe.set_progress_bar_config(disable=True)
            t = time.monotonic()
            with Image.open(reference(row)) as image:
                result, diag = render(model, cfg, row, image)
            if result.size != (1024, 1024):
                raise ValueError(result.size)
            result.save(path)
            meta = dict(row=row, settings=cfg, reference_sha256=sha, png_sha256=digest(path),
                        diagnostics=diag, elapsed_seconds=time.monotonic() - t)
            write(path.with_suffix(".json"), meta)
        times.append(meta["elapsed_seconds"])
        if n == 1 or n % 10 == 0 or n == len(pairs):
            state = dict(method=method, lane=lane, completed=n, elapsed=time.monotonic()-start,
                         seconds_per_image=statistics.mean(times),
                         peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
            write(folder.parent / f"lane-{lane}.json", state)
            out.commit()
            print(state, flush=True)
    return state


def validated(method, pairs):
    cfg = settings(method)
    if len(pairs) != (180 if method in STYLE else 1170):
        raise ValueError(method)
    for row, sha in pairs:
        path = Path("/out") / method / "images" / (row["case_id"] + ".png")
        if digest(reference(row)) != sha:
            raise ValueError(row["case_id"])
        meta = check(path, row, sha, cfg)
        yield row, sha, path, meta


@app.function(image=metric, gpu="T4", memory=8192, timeout=3600, scaledown_window=2,
              retries=0, volumes=volumes)
def score(method, pairs):
    import benchmark_metrics as m
    out.reload()
    folder = Path("/out") / method
    records = [dict(condition="baseline", row=row, reference=str(reference(row)), reference_sha256=sha,
                    generated=str(path), category=m.category(row))
               for row, sha, path, _ in validated(method, pairs)]

    def validate(plan, account):
        if len({r["row"]["case_id"] for r in plan["records"]}) != len(pairs):
            raise ValueError("Incomplete split")

    result = m.evaluate(dict(records=records), folder/"scores.json", "cuda", 32,
                        checkpoint=folder/"checkpoint.json", validator=validate)
    write(folder/"summary.json", dict(settings=settings(method), summary=result["summary"]))
    out.commit()
    cache.commit()
    return result["summary"]


@app.function(image=csd, gpu="L4", memory=8192, timeout=900, scaledown_window=2,
              retries=0, volumes=volumes)
def style_score(pairs):
    import subprocess
    import style_eval as ev
    from PIL import Image
    out.reload()
    cache.reload()
    weights, source = Path("/cache/csd.bin"), Path("/cache/clip_model.py")
    for path, url, sha in ((weights, ev.URL, ev.SHA), (source, ev.CLIP, ev.CLIP_SHA)):
        valid = False
        if path.exists():
            with path.open("rb") as stream:
                valid = hashlib.file_digest(stream, "sha256").hexdigest() == sha
        if not valid:
            subprocess.run(["curl", "-fsSL", "--retry", "2", url, "-o", str(path)], check=True)

    def crop(path):
        with Image.open(path) as im:
            w, h = im.size
            size = (224, int(h*224/w)) if w < h else (int(w*224/h), 224)
            x, y = [round((s-224)/2) for s in size]
            return im.convert("RGB").resize(size, Image.Resampling.BICUBIC).crop((x, y, x+224, y+224)).tobytes()

    refs = [row["reference_id"] for row, _ in pairs[::9]]
    if len(set(refs)) != 20 or any(row["reference_id"] != refs[i//9] for i, (row, _) in enumerate(pairs)):
        raise ValueError("CSD requires 20 ordered groups of nine")
    pixels = [crop(reference(row)) for row, _ in pairs[::9]]
    rows = []
    for method in STYLE:
        for row, sha, path, meta in validated(method, pairs):
            pixels.append(crop(path))
            rows.append(dict(method=method, case_id=row["case_id"], reference_id=row["reference_id"],
                             style=row["identity_term"], resolution="1024x1024",
                             generated_sha256=meta["png_sha256"], reference_sha256=sha))
    scores, run = ev.encode(b"".join(pixels), "cuda", str(weights), str(source))
    for row, value in zip(rows, scores, strict=True):
        row["CSD"] = value
    folder = Path("/out/csd")
    folder.mkdir(exist_ok=True)
    ev.save_csv(folder/"per_image.csv", rows)
    means = {m: statistics.mean(r["CSD"] for r in rows if r["method"] == m) for m in STYLE}
    write(folder/"run.json", dict(run, revision=ev.REV, sha256=ev.SHA, clip=ev.CLIP, means=means))
    cache.commit()
    out.commit()
    return means


def split(method, pairs):
    return pairs[1170:] if method in STYLE else pairs[:1170]


def pilot_cases(group):
    return [group[i*len(group)//PILOT] for i in range(PILOT)]


def estimate(states, pairs, reserve=RESERVE):
    work = {}
    for state in states:
        method = state["method"]
        count = len(split(method, pairs)) - PILOT
        lanes = 1 if method in STYLE else LANES
        startup = max(90, state["elapsed"] - PILOT * state["seconds_per_image"])
        work[method] = lanes * startup + count * state["seconds_per_image"]
    pilot_cost = sum(s["elapsed"] for s in states) * RATE
    return work, pilot_cost, pilot_cost + 1.1 * sum(work.values()) * RATE + reserve


@app.function(image=base, timeout=84000, retries=0)
def run(mode, pairs, budget, scope):
    selected = {"all": METHODS, "style": STYLE, "subject": METHODS[3:],
                "conceptrol": ("conceptrol",), "ip-plus": ("ip-plus",)}[scope]
    reserve = RESERVE if scope == "all" else 1.25
    if mode != "metrics":
        stage.remote(pairs, scope)
        jobs = [generate.spawn(m, "pilot", pilot_cases(split(m, pairs)), 600) for m in selected]
        states = [job.get() for job in jobs]
        work, pilot_cost, total = estimate(states, pairs, reserve)
        print(dict(pilots=states, estimated_usd=total, budget=budget), flush=True)
        if mode == "pilot" or total > budget:
            return dict(estimated_usd=total, full_generation=False)
        available = (budget - reserve - pilot_cost) / RATE
        for methods in (STYLE, ("ip-plus",), ("conceptrol",)):
            jobs = []
            for m in methods:
                if m not in selected:
                    continue
                group = split(m, pairs)
                lanes = 1 if m in STYLE else LANES
                seconds = available * work[m] / sum(work.values()) / lanes
                jobs.extend(generate.spawn(m, i, group[i::lanes], seconds) for i in range(lanes))
            for job in jobs:
                job.get()
    results = {m: score.remote(m, split(m, pairs)) for m in selected}
    if scope in ("style", "all"):
        results["CSD"] = style_score.remote(pairs[1170:])
    print(results, flush=True)
    return results


@app.local_entrypoint()
def main(mode: str = "pilot", scope: str = "all", budget: float = 0.):
    profile, default, ceiling = {
        "style": ("method-comparison-dbpp", 9., 9.),
        "subject": ("woojin716", 22., 22.),
        "conceptrol": ("woojin716", 21.75, 21.75),
        "ip-plus": ("woojin716", 21.75, 21.75),
        "all": ("woojin716", 22., 25.),
    }[scope]
    if (os.environ.get("MODAL_PROFILE") != profile or os.environ.get("MODAL_TOKEN_ID")
            or os.environ.get("MODAL_TOKEN_SECRET")):
        raise ValueError(f"Select MODAL_PROFILE={profile} and unset token overrides")
    budget = budget or default
    if mode not in ("pilot", "full", "metrics") or not 4 <= budget <= ceiling:
        raise ValueError(f"Use pilot/full/metrics and a budget of $4–{ceiling}")
    job = run.spawn(mode, prepare(), budget, scope)
    print("SUBMITTED", job.object_id, flush=True)


if __name__ == "__main__":
    pairs = prepare()
    print({m: len(split(m, pairs)) for m in METHODS})
    print(f"L4 ${RATE*3600:.3f}/h including CPU and memory, assumed 90s startup per worker")
    for seconds in (15, 20, 23, 25, 30):
        states = [dict(method=m, elapsed=90+PILOT*seconds, seconds_per_image=seconds) for m in METHODS]
        print(f"{seconds} s/image: ${estimate(states, pairs)[2]:.2f}")
