# VLA_article

Экспериментальный пайплайн: 2D LiDAR + RGB + лёгкая VLM, плюс виртуальный лидар в 3D-комнате.
Собрано из статей/датасетов, перечисленных ниже; метрики посчитаны на реальных данных KIT.

## Структура

| Папка | Что внутри |
|---|---|
| `kit_vlm_metrics/` | Jupyter-ноутбук `experiment.ipynb`, `lidar_lab.py`, `config.yaml`, `RESULTS.md`, `outputs/` — сравнение 4 форматов лидара (RGB-only / BEV / range-image / LiDAR-токены) на датасете KIT с локальной SmolVLM2-500M |
| `room_lidar/` | Первый эксперимент: ReplicaCAD `apt_0` в одном меше (`apt_0_scene.ply`), Open3D `RaycastingScene` скан из точки `(-1.33, 1.0, 2.38)` м, картинки и `.npz` |
| `interactive_viewer/` | Веб-просмотрщик Three.js: комната `apt_0`, клик по комнате ставит лидар, `/api/scan` пересчитывает скан (Open3D), позиция сохраняется в `state.json` |

## Источники (статьи / данные)

PDF-файлы статей лежат в `articles/`, соответствие «файл → что взято» — в [`articles/SOURCES.md`](articles/SOURCES.md).

- **Данные и постановка:** Rüdt et al., *Vision-Language Model Reasoning for Contextual Semantic Mapping in Intralogistics*, IEEE ETFA 2026 — [arXiv:2606.24814](https://arxiv.org/abs/2606.24814), [DOI 10.35097/qx7b62vnbercxzj9](https://doi.org/10.35097/qx7b62vnbercxzj9) (CC BY 4.0, RADAR4KIT), [локальный PDF](articles/Ruedt_2026_KIT_contextual_semantic_mapping_arXiv2606.24814.pdf).
- **Метрики:** Chen et al., *SpatialVLM*, CVPR 2024 — [`valid format` и `In range [50, 200]%`](https://openaccess.thecvf.com/content/CVPR2024/html/Chen_SpatialVLM_Endowing_Vision-Language_Models_with_Spatial_Reasoning_Capabilities_CVPR_2024_paper.html) (0.5×–2× от GT); [arXiv:2401.12168](https://arxiv.org/abs/2401.12168), [локальный PDF](articles/Chen_2024_SpatialVLM_CVPR.pdf).
- **Baseline:** Chae et al., *ViLaR-IMO*, ICTC 2026 — [PDF](https://iotlab.skku.edu/publications/international-conference/ICTC2026_Robot_Motion_Control_with_Isaac_Sim_v1_0.pdf), [локальный PDF](articles/Chae_2026_ViLaR-IMO_ICTC.pdf) — training-free Camera–2D LiDAR fusion (bbox → угол → медиана дальностей).
- **Комната:** Straub et al., *The Replica Dataset*, [arXiv:1906.05797](https://arxiv.org/abs/1906.05797), [локальный PDF](articles/Straub_2019_Replica_arXiv1906.05797.pdf); ReplicaCAD `apt_0` — [ai-habitat/ReplicaCAD_dataset](https://huggingface.co/datasets/ai-habitat/ReplicaCAD_dataset) (CC BY 4.0), [Habitat 2.0, NeurIPS 2021](https://arxiv.org/abs/2106.14405), [локальный PDF](articles/Szot_2021_Habitat2_ReplicaCAD_arXiv2106.14405.pdf).
- **Синтетический лидар:** Manivasagam et al., *LiDARsim*, CVPR 2020 — [arXiv:2006.09348](https://arxiv.org/abs/2006.09348), [CVPR openaccess](https://openaccess.thecvf.com/content_CVPR_2020/html/Manivasagam_LiDARsim_Realistic_LiDAR_Simulation_by_Leveraging_the_Real_World_CVPR_2020_paper.html), [локальный PDF](articles/Manivasagam_2020_LiDARsim_CVPR.pdf) — первое пересечение луча с мешем; реализация на Open3D `t.geometry.RaycastingScene`.
- **Модель:** [HuggingFaceTB/SmolVLM2-500M-Video-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct), семейство — [arXiv:2504.05299](https://arxiv.org/abs/2504.05299), [локальный PDF](articles/SmolVLM_2025_arXiv2504.05299.pdf); альтернатива — [Qwen2.5-VL, arXiv:2502.13923](https://arxiv.org/abs/2502.13923), [локальный PDF](articles/Qwen_2025_Qwen2.5-VL_arXiv2502.13923.pdf) через Ollama.

## Результаты KIT + SmolVLM2-500M (16 объектов × 4 формата, 96 с на Mac MPS)

| Формат | valid | within 0.5–2× (от valid) | MAE, м | latency |
|---|---:|---:|---:|---:|
| geometric_baseline | 16/16 | — | 0.037 | — |
| rgb_only | 16/16 | 12.5% | 3.866 | 1122 мс |
| bev | 13/16 | 46.2% | 1.427 | 2121 мс |
| range_image | 16/16 | 0% | 177.1 | 1587 мс |
| lidar_tokens | 10/16 | 100% | 0.080 | 1086 мс |

Подробности: `kit_vlm_metrics/RESULTS.md`.

## Быстрый запуск

### KIT-ноутбук

```bash
cd kit_vlm_metrics
pip install -r requirements.txt -r requirements-hf.txt
jupyter notebook experiment.ipynb
```

Данные (~77 МБ) скачаются в `kit_vlm_metrics/data` при первом запуске ноутбука
по ссылке RADAR4KIT из `config.yaml`. Модель должна быть в кэше HuggingFace
(`local_files_only: true`); для скачивания поставить `local_files_only: false`.
Альтернативный backend: `config.yaml` → `vlm.backend: ollama`, `vlm.model: qwen2.5vl:3b`.

### Скан комнаты

```bash
cd room_lidar
pip install numpy open3d matplotlib
# Apple Silicon: brew install libusb
python room_scan_open3d.py
```

### Интерактивный просмотрщик

```bash
cd room_lidar && cd ..   # из корня репозитория
python interactive_viewer/server.py
# открыть http://127.0.0.1:8765/interactive.html
```

Сервер читает геометрию из `../room_lidar` (`apt_0_scene.ply` + sidecar-файлы),
при клике по комнате пересчитывает скан через Open3D и сохраняет точку в
`interactive_viewer/state.json` (не коммитится).

## Ограничения данных

- В официальном архиве KIT два GT-файла обрезаны (`frames/0023`, `frames/0031`) — загрузчик их пропускает.
- В KIT нет семантических меток классов и поз робота: считается frame-level дистанция, не map-level mIoU/PQ.
- Пилот: 16 объектов, один seed; для статьи увеличить выборку.
