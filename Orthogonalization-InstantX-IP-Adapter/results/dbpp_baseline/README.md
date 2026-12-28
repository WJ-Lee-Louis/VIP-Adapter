# InstantX IP-Adapter · DreamBench++ baseline

The two runs use 150 subjects × 9 prompts each, seed 42, 1024 × 1024, 24 steps, guidance 3.5, projection off and SSG off.
The metrics.csv table reports subject macro means. Each scale has an original scores JSON with per-case hashes and a summary JSON with class breakdowns.
The generated paths in the JSON refer to Modal. Local originals are in ~/Downloads/InstantX-IP-Adapter-DreamBench++/scale-{scale}/{case_id}.png.
The manifest and evaluation protocol are in ../../outputs/benchmark_metrics_v1/pairs.json and ../../scripts/benchmark_metrics.py.
The 0.7 baseline is in ../../outputs/benchmark_metrics_v1 and scales 0.8 and 0.9 are in ../runpod/ablation_20261026.

Run `python summarize_scales.py` to regenerate `scale_sweep.csv`. It verifies the same 1,350 case IDs, reference IDs, reference hashes and target prompts across the five scales. Each scale has an overall row and a style row for the 20 references and 180 prompts used in MegaStyle evaluation.
