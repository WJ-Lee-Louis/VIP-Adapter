# MegaStyle-FLUX on DreamBench++ styles

This run covers 180 cases, with nine prompts for each of 20 reference images. The input manifest is the style subset of the selected-reference DreamBench++ baseline at `../Orthogonalization-InstantX-IP-Adapter/outputs/benchmark_metrics_v1/pairs.json`. The original prompts include the dataset's style wording. The reference files are read from the local `flux_kontext/data` mirror and checked against the baseline SHA-256 values.

## Models and settings

- [Tencent/MegaStyle](https://github.com/Tencent/MegaStyle/tree/5458b30623a92d5b84074150e57911ed8c0bc4bb) is cloned into the ignored `upstream/` directory. Its original files and license are unchanged.
- [MegaStyle weights](https://huggingface.co/Gaojunyao/MegaStyle/tree/8ac053fb78602495e3a932789ccc6f5edbed943e) include the FLUX LoRA and the SigLIP style encoder. The FLUX.1-dev and SigLIP revisions are in runtime.py.
- The native pipeline runs in BF16 with LoRA alpha 1, shifted RoPE, embedded guidance 3.5, 30 steps and seed 42. The primary run resizes each original reference to 512 × 512 and generates directly at 512 × 512, following [Tencent's inference example](https://github.com/Tencent/MegaStyle/blob/5458b30623a92d5b84074150e57911ed8c0bc4bb/inference.py). Evaluation uses the original selected reference. The IP-Adapter baseline uses 24 steps.
- The standard evaluator is the existing pinned CLIP ViT-B/32 and DINO ViT-S/16 pipeline. The additional style score is the cosine between normalized MegaStyle-Encoder pooled features of the original reference and output, following upstream style_score.py. The encoder is from the same release as the generator. Interpret this as a supplementary measure.
- The headline scores give equal weight to each reference after taking the mean over its nine prompts. No score is multiplied by 100.

## Outputs

| Inference | Report directory | Original PNG directory |
|---|---|---|
| 512 × 512 (primary) | `results_512/` | `~/Downloads/MegaStyle-DreamBench++-style-512/` |

The files in the report directory contain the aggregate CSV, per-image and per-reference tables, unrounded scores, settings and hashes. Paths under /results and /refs inside scores.json are from the remote evaluator. The verified IP-Adapter comparison rows are in `../Orthogonalization-InstantX-IP-Adapter/results/dbpp_baseline/scale_sweep.csv`.

## Reproduce from this folder

Use the repository's Modal environment and the louislee profile. If upstream is absent, clone https://github.com/Tencent/MegaStyle.git into upstream and check out the commit above. The existing workspace uses the freecus-method-comparison-models volume, including the pinned SigLIP, CLIP and DINO caches. The stage command uses the workspace's dreamo-huggingface secret to access the gated FLUX files.

```sh
export MODAL_PROFILE=method-comparison-dbpp
../.venv-flux/bin/modal run stage.py
../.venv-flux/bin/modal run -d runtime.py
```

The second command submits generation asynchronously. The first worker generates prompt index 0, then eight more workers process indices 1 through 8. Each worker commits after each PNG and verifies existing outputs on resume. After all nine workers finish, run the following commands.

```sh
../.venv-flux/bin/modal run evaluate.py
../.venv-flux/bin/python collect.py
```

The collector checks the 180 image hashes and recomputes the aggregate metrics. Use a separate volume and output path if changing inputs or settings.

## Verified 512 × 512 run on 2026-12-28

[Generation](https://modal.com/apps/louislee/main/ap-qwrHuywfzefBO5zfTOc7Rl) completed all 180 cases. [Evaluation](https://modal.com/apps/louislee/main/ap-3CD6ZUs70YYDAHa0tITGdy) completed both scoring jobs. All 180 PNG hashes matched the scores. See [metrics.csv](results_512/metrics.csv) for unrounded means and [per_image.csv](results_512/per_image.csv) for case-level results.
