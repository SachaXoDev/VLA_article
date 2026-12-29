# KIT RGB + 2D LiDAR + SmolVLM2: pilot result

Run: 16 objects (min 5 laser hits), 4 input formats, 64 VLM queries.
Backend: `HuggingFaceTB/SmolVLM2-500M-Video-Instruct` (500M, local transformers,
Apple Silicon MPS, greedy, max_new_tokens=64). Wall time: **96 s**.

Metrics:
- `valid_format_rate` — parsed JSON object with numeric `distance_m` (strict, prompt asked for JSON);
- `within_0_5x_2x` — of valid answers, prediction within 0.5×–2× of LiDAR GT (SpatialVLM, CVPR 2024);
- `MAE` / `median AE` — metres (additional);
- `latency` — mean per query, ms.

| Format | valid n/16 | valid_format_rate | within_0.5x_2x (of valid) | within of all | MAE, m | median AE, m | latency, ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| geometric_baseline (ViLaR-IMO fusion) | 16 | 100% | — | — | 0.037 | 0.009 | — |
| RGB only | 16 | 100% | 12.5% | 12.5% | 3.866 | 2.891 | 1122 |
| RGB + BEV | 13 | 81.2% | 46.2% | 37.5% | 1.427 | 1.417 | 2121 |
| RGB + range_image | 16 | 100% | 0% | 0% | 177.11 | 177.44 | 1587 |
| RGB + lidar_tokens | 10 | 62.5% | 100% | 62.5% | 0.080 | 0.026 | 1086 |

## Observations

- `lidar_tokens` is the only format with accurate distance: 10/16 strict-JSON answers,
  all within 0.5×–2× of GT, MAE 8 cm. The other 6 answers were bare numbers
  (`3.07`, `2.85`, ...) or a truncated JSON object, i.e. the model knew the value
  but failed strict output format. With lenient numeric parsing: 16/16, MAE 0.367 m,
  in-range 94%.
- `bev` (rings 1 m, robot at centre) is only partially readable by the 500M model:
  predictions cluster at 1.0–1.5 m / 8 m; valid JSON 13/16.
- `range_image` fails systematically: model outputs 180.0 (confuses azimuth axis with
  range axis). 500M VLM cannot read a range-vs-azimuth plot in this prompt/scale.
- `rgb_only` is the worst (MAE 3.87 m): monocular distance from a small 500M VLM.
- deterministic `geometric_baseline` (bbox angle → median LiDAR range) is near-exact
  (MAE 3.7 cm) and should be reported as the upper/reference baseline.

## Data note

KIT dataset (DOI 10.35097/qx7b62vnbercxzj9) has two truncated GT files in the official
archive: `frames/0023/sam1_gt_instances.json`, `frames/0031/sam1_gt_instances.json`;
skipped by the loader (72/74 frames usable). No class labels or robot poses in the
public archive → frame-level distance task only.

## References used by the experiment

- KIT contextual semantic mapping dataset/paper: [arXiv:2606.24814](https://arxiv.org/abs/2606.24814) (IEEE ETFA 2026), [DOI 10.35097/qx7b62vnbercxzj9](https://doi.org/10.35097/qx7b62vnbercxzj9), [PDF](../articles/Ruedt_2026_KIT_contextual_semantic_mapping_arXiv2606.24814.pdf).
- SpatialVLM quantitative metrics (`valid format`, `In range [50, 200]%`): Chen et al., CVPR 2024 — [paper](https://openaccess.thecvf.com/content/CVPR2024/html/Chen_SpatialVLM_Endowing_Vision-Language_Models_with_Spatial_Reasoning_Capabilities_CVPR_2024_paper.html), [arXiv:2401.12168](https://arxiv.org/abs/2401.12168), [PDF](../articles/Chen_2024_SpatialVLM_CVPR.pdf).
- Camera–2D LiDAR fusion baseline: ViLaR-IMO (ICTC 2026) — [paper](https://iotlab.skku.edu/publications/international-conference/ICTC2026_Robot_Motion_Control_with_Isaac_Sim_v1_0.pdf), [PDF](../articles/Chae_2026_ViLaR-IMO_ICTC.pdf).
- Model: [HuggingFaceTB/SmolVLM2-500M-Video-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct); family paper [arXiv:2504.05299](https://arxiv.org/abs/2504.05299), [PDF](../articles/SmolVLM_2025_arXiv2504.05299.pdf); alternative [Qwen2.5-VL, arXiv:2502.13923](https://arxiv.org/abs/2502.13923), [PDF](../articles/Qwen_2025_Qwen2.5-VL_arXiv2502.13923.pdf).
