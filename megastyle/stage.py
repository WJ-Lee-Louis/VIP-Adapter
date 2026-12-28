from pathlib import Path

import modal

app = modal.App("megastyle-models")
cache = modal.Volume.from_name("freecus-method-comparison-models")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("huggingface_hub==0.34.3", "hf_transfer==0.1.9")
    .env({"HF_HOME": "/cache/huggingface", "HF_HUB_ENABLE_HF_TRANSFER": "1"})
)


@app.function(
    image=image,
    volumes={"/cache": cache},
    secrets=[modal.Secret.from_name("dreamo-huggingface")],
    timeout=2400,
)
def stage():
    from huggingface_hub import snapshot_download

    for repo, rev, patterns in [
        (
            "Gaojunyao/MegaStyle",
            "8ac053fb78602495e3a932789ccc6f5edbed943e",
            ["megastyle_flux.safetensors", "megastyle_encoder.pth"],
        ),
        (
            "black-forest-labs/FLUX.1-dev",
            "3de623fc3c33e44ffbe2bad470d0f45bccf2eb21",
            [
                "ae.safetensors",
                "flux1-dev.safetensors",
                "text_encoder/model.safetensors",
                "text_encoder_2/*",
            ],
        ),
    ]:
        p = Path(snapshot_download(repo, revision=rev, allow_patterns=patterns))
        cache.commit()
        print(
            p,
            [
                (q.name, q.stat().st_size)
                for q in p.rglob("*")
                if q.is_file() and q.stat().st_size > 1000000
            ],
            flush=True,
        )
