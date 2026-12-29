# LiDAR format lab (RGB + 2D LiDAR + VLM)

Готовый Jupyter-ноутбук под требования: реальные данные (RGB + 2D LiDAR + маски),
лёгкая модель, конфигурируемый пайплайн, стандартные метрики и время.

## Файлы

- `experiment.ipynb` — ноутбук: загрузка KIT → визуализация → baseline → VLM-бенчмарк → метрики.
- `lidar_lab.py` — функции: загрузка/парсинг датасета, BEV/range-image/LiDAR-токены, локальный HF VLM (SmolVLM2) и Ollama-клиент, метрики.
- `config.yaml` — конфиг: `vlm.backend` (`hf`/`ollama`), `vlm.model`, форматы, число объектов.
- `RESULTS.md` — результаты пилотного прогона.
- `requirements.txt` — базовые зависимости.

## Запуск

```bash
cd lidar_lab
pip install -r requirements.txt   # numpy pillow pyyaml requests
# HF backend (SmolVLM2-500M):
pip install torch transformers
pip install -r requirements-hf.txt
jupyter notebook experiment.ipynb
```

Модель по умолчанию: `HuggingFaceTB/SmolVLM2-500M-Video-Instruct` (500M, локально, MPS/CPU).
Для неё нужны `torch` и `transformers` (проверено на torch 2.15 / transformers 5.22).

Альтернатива — `qwen2.5vl:3b` через Ollama: в `config.yaml` поставить
`backend: ollama`, `model: qwen2.5vl:3b`; затем `ollama serve && ollama pull qwen2.5vl:3b`.

Данные (~77 МБ, CC BY 4.0) скачиваются в `./data` при первом запуске (RADAR4KIT,
DOI 10.35097/qx7b62vnbercxzj9).

## Задача и метрики

Цель: по RGB с зелёной подсветкой целевой маски и данным 2D-лидара оценить
дистанцию до объекта. Ground truth — медиана дальности лазерных точек в маске
(в `laser.json` есть `(u,v) ↔ (x,y)`).

Форматы: `rgb_only`, `bev`, `range_image`, `lidar_tokens`.
Метрики:
- `valid_format_rate` — доля ответов, распарсенных как JSON с `distance_m`;
- `within_0_5x_2x` — среди валидных, доля ответов в 0.5×–2× от GT (SpatialVLM, CVPR 2024);
- `mae_m`, `median_ae_m`, `mean_latency_ms` — дополнительные/системные.

Baseline: `geometric_baseline` — training-free fusion из ViLaR-IMO
(угол bbox → медиана дальностей лазерных точек в угловом диапазоне).

## Результаты

См. `RESULTS.md` и `outputs/results.json`, `outputs/summary.json`.
Кратко: `lidar_tokens` — лучший формат для SmolVLM2-500M (MAE 0.08 м на 10 валидных
JSON-ответах, 100% in-range); BEV и range_image 500M-модель читает плохо;
RGB-only — MAE 3.9 м. Baseline geometric fusion — MAE 0.037 м.

## Ограничения

- В архиве KIT обрезаны два GT-файла (`frames/0023`, `frames/0031`) — пропускаются.
- Нет семантических меток классов и поз робота → frame-level задача по дистанции.
- 16 объектов — пилот; для статьи увеличить выборку/число seed.
