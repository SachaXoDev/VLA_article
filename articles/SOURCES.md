# Источники и что именно из них взято

| Файл | Статья / источник | Ссылки | Что использовано |
|---|---|---|---|
| `Ruedt_2026_KIT_contextual_semantic_mapping_arXiv2606.24814.pdf` | Rüdt et al., *Vision-Language Model Reasoning for Contextual Semantic Mapping in Intralogistics*, IEEE ETFA 2026 | [arXiv:2606.24814](https://arxiv.org/abs/2606.24814) · [DOI датасета](https://doi.org/10.35097/qx7b62vnbercxzj9) · [PDF](Ruedt_2026_KIT_contextual_semantic_mapping_arXiv2606.24814.pdf) | **Данные и постановка**: датасет KIT (DOI `10.35097/qx7b62vnbercxzj9`), структура кадров RGB + 2D LiDAR + маски, задача frame-level |
| `Chen_2024_SpatialVLM_CVPR.pdf` | Chen et al., *SpatialVLM: Endowing Vision-Language Models with Spatial Reasoning Capabilities*, CVPR 2024 | [CVPR openaccess](https://openaccess.thecvf.com/content/CVPR2024/html/Chen_SpatialVLM_Endowing_Vision-Language_Models_with_Spatial_Reasoning_Capabilities_CVPR_2024_paper.html) · [arXiv:2401.12168](https://arxiv.org/abs/2401.12168) · [PDF](Chen_2024_SpatialVLM_CVPR.pdf) | **Метрики**: `valid format rate` и `In range [50, 200]%` (ответ в 0.5×–2× от GT) |
| `Chae_2026_ViLaR-IMO_ICTC.pdf` | Chae, Hwang, Jeong, *ViLaR-IMO: Vision-Language Route Selection with Camera–2D LiDAR Fusion for Indoor Robots*, ICTC 2026 | [PDF (SKHU)](https://iotlab.skku.edu/publications/international-conference/ICTC2026_Robot_Motion_Control_with_Isaac_Sim_v1_0.pdf) · [PDF](Chae_2026_ViLaR-IMO_ICTC.pdf) | **Baseline**: training-free camera–2D LiDAR fusion (bbox → угол → медиана дальностей); идея 2D LiDAR + VLM |
| `Straub_2019_Replica_arXiv1906.05797.pdf` | Straub et al., *The Replica Dataset: A Digital Replica of Indoor Spaces*, 2019 | [arXiv:1906.05797](https://arxiv.org/abs/1906.05797) · [PDF](Straub_2019_Replica_arXiv1906.05797.pdf) | **Комната**: концепция Replica; `apt_0` в ReplicaCAD — реконструкция FRL-квартиры Replica |
| `Szot_2021_Habitat2_ReplicaCAD_arXiv2106.14405.pdf` | Szot et al., *Habitat 2.0: Training Home Assistants to Rearrange their Habitat*, NeurIPS 2021 | [arXiv:2106.14405](https://arxiv.org/abs/2106.14405) · [ReplicaCAD на HF](https://huggingface.co/datasets/ai-habitat/ReplicaCAD_dataset) · [PDF](Szot_2021_Habitat2_ReplicaCAD_arXiv2106.14405.pdf) | **ReplicaCAD**: датасет `ai-habitat/ReplicaCAD_dataset` (CC BY 4.0), ассеты и сцены `apt_0` |
| `Manivasagam_2020_LiDARsim_CVPR.pdf` | Manivasagam et al., *LiDARsim: Realistic LiDAR Simulation by Leveraging the Real World*, CVPR 2020 | [arXiv:2006.09348](https://arxiv.org/abs/2006.09348) · [CVPR openaccess](https://openaccess.thecvf.com/content_CVPR_2020/html/Manivasagam_LiDARsim_Realistic_LiDAR_Simulation_by_Leveraging_the_Real_World_CVPR_2020_paper.html) · [PDF](Manivasagam_2020_LiDARsim_CVPR.pdf) | **Метод синтетического лидара**: трассировка лучей из точки, первое пересечение с мешем |
| `Qwen_2025_Qwen2.5-VL_arXiv2502.13923.pdf` | Bai et al., *Qwen2.5-VL Technical Report* | [arXiv:2502.13923](https://arxiv.org/abs/2502.13923) · [PDF](Qwen_2025_Qwen2.5-VL_arXiv2502.13923.pdf) | **Альтернативная модель** (`qwen2.5vl:3b` через Ollama, `backend: ollama`) |
| `SmolVLM_2025_arXiv2504.05299.pdf` | *SmolVLM: Redefining small and efficient multimodal models* | [arXiv:2504.05299](https://arxiv.org/abs/2504.05299) · [модель на HF](https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct) · [PDF](SmolVLM_2025_arXiv2504.05299.pdf) | **Семейство лёгких VLM**; конкретная модель — HF card `HuggingFaceTB/SmolVLM2-500M-Video-Instruct` |

## Где что лежит в репозитории

- KIT-эксперимент и метрики: `kit_vlm_metrics/` (`RESULTS.md`, `experiment.ipynb`).
- ReplicaCAD-скан: `room_lidar/`.
- Интерактивный просмотрщик: `interactive_viewer/`.
- Ссылки на статьи также в корневом `README.md`.
