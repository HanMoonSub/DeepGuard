# Experiment code

Code for the cost measurements, checks and statistics of the FF++/B0 and KoDF/B5 experiments
run before the official-split re-training. Results and data are not kept in this repository.

| File | What it does |
|---|---|
| `latency/crop_latency_t4.ipynb` | Params, FLOPs and face-crop latency. No data or weights needed |
| `latency/file_latency_t4.ipynb` | Crop and whole-file latency of Full, High-only and Simple Fusion |
| `latency/file_latency_t4_with_backbone.ipynb` | Whole-file latency of the same 60 videos, with Backbone-only High added |
| `checks/shape_conf_check.py` | Module shapes, parameter counts and boundary cases of the `conf` aggregation |
| `stats/group_bootstrap.py` | Paired bootstrap CIs over groups of videos that share an original or a person |

- The notebooks run on a Colab T4 and check out commit `dcaeea1`. The whole-file ones need the
  team's checkpoints in Google Drive.
- `group_bootstrap.py` needs the per-video score files, which are shared only within the team.
- The training code for the new official split is `train_eff_gcvit.py` and `run_queue.py` in the
  repository root.
