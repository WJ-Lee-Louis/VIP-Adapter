# FLUX.1 Kontext [dev] resolution check

The 2026-12-28 check verified all three Modal shard records in `vip-kontext-dbpp-a100/dbpp` against the local [generator](run.py) and [configuration](config.json). All three recorded Diffusers 0.35.1, BF16, seed 42, 30 steps, guidance 2.5 and output dimensions of 1024 × 1024. The generator SHA-256 was `fdabb7113e70299ae58fc24aa6cce052ace360880bf7a826b700bbe80da3f970`.

All 150 selected references are 1024 × 1024. Each goes to the pipeline as an RGB image. The [Diffusers 0.35.1 pipeline](https://github.com/huggingface/diffusers/blob/v0.35.1/src/diffusers/pipelines/flux/pipeline_flux_kontext.py#L958-L968) chooses the closest supported reference aspect ratio. Its [square resolution](https://github.com/huggingface/diffusers/blob/v0.35.1/src/diffusers/pipelines/flux/pipeline_flux_kontext.py#L82-L100) and [default output area](https://github.com/huggingface/diffusers/blob/v0.35.1/src/diffusers/pipelines/flux/pipeline_flux_kontext.py#L870-L880) both yield 1024 × 1024 here.

The [Black Forest Labs CLI](https://github.com/black-forest-labs/flux/blob/main/src/flux/cli_kontext.py#L143-L150) uses 30 steps and guidance 2.5. The run explicitly passed both, overriding the library defaults of 28 and 3.5. The [model card](https://huggingface.co/black-forest-labs/FLUX.1-Kontext-dev) also uses guidance 2.5.

All 1,350 files in `~/Downloads/FLUX_Kontext/DreamBench_Plus/` measured 1024 × 1024. Each SHA-256 matched the corresponding per-case score in `results/dreambench_plus/kontext1024-s42/metrics.json` on the Modal volume.
