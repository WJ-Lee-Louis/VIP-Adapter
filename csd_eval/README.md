# DreamBench++ Style CSD evaluation

Run from the repository root with the Modal CLI authenticated to the woojin716 workspace.

```sh
.venv-flux/bin/python csd_eval/evaluate.py prepare
.venv-flux/bin/python csd_eval/evaluate.py modal
.venv-flux/bin/python csd_eval/summarize.py
```

The input folders are `../DreamBench_Plus_images/USO` and `../DreamBench_Plus_images/VIP-Adapter(0.8)`. File names identify the same 180 cases in each folder, 160-00 through 179-08. The USO manifest defines reference assignments. The script verifies original USO PNGs and 20 reference files against recorded hashes. VIP-Adapter assignments rely on file names. Input hashes are saved in `modal/per_image.csv`.

The score is the cosine similarity of the generated and reference style embeddings using the [CSD ViT-L checkpoint](https://huggingface.co/tomg-group-umd/CSD-ViT-L/tree/5bc26a6fb0487f3f00a2a7313135103a005b1b67). See [CSD implementation](https://github.com/learn2phoenix/CSD/blob/3a9df32605b869eceb704897839be80977a9f1ea/CSD/model.py) and [evaluation transform](https://github.com/learn2phoenix/CSD/blob/3a9df32605b869eceb704897839be80977a9f1ea/CSD/loss_utils.py). The evaluation uses the style projection, FP32 inference, and no score clipping or percentage scaling. Each reference has nine prompts so the mean across cases equals the mean across references. Positive differences favor VIP-Adapter. The [authors' notice](https://github.com/learn2phoenix/CSD#disclaimer) reports a discrepancy between released weights and published results. Use the same checkpoint for comparisons.

The Modal job receives only the 380 resized crops. Results go to `modal/`. Running the evaluation again replaces those result files.

## Full comparison on 2026-12-30

The following commands run the expanded evaluation and leave the previous two-method files in `modal/` intact.

```sh
.venv-flux/bin/python csd_eval/comparison.py
.venv-flux/bin/python csd_eval/evaluate.py comparison
.venv-flux/bin/python csd_eval/summarize_comparison.py
```

The first command verifies the 14 folders without GPU use. The second repeats input verification before submitting one L4 job to woojin716. Both 0.7 settings use the nested dreambench_plus folder and accompanying execution records. The other images are matched against historical score records or the USO bundle index. The Kontext records are a subset of the saved FLUX Kontext metrics on the original Modal volume. The comparison covers only the downloaded settings. Missing methods receive no score.

The third command checks every original USO and VIP-Adapter(0.8) result and compares the case mean with the reference mean. The comparison directory includes summary.csv sorted by mean CSD, by_style.csv with nine prompts per row, paired.csv with one row per case, per_image.csv with hashes, run.json and validation.json. All scores use the same checkpoint, reference images and preprocessing described above.

UNO, XVerse and MOSAIC are intentionally outside this style comparison. Diptych was pending because its generated images were unavailable in the supplied directory.
