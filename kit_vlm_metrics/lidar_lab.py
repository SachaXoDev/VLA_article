"""Core helpers for the KIT RGB + 2D LiDAR VLM notebook.

Dataset: Contextual Semantic Mapping Dataset for Intralogistics
DOI 10.35097/qx7b62vnbercxzj9 (CC BY 4.0)
Paper: https://arxiv.org/abs/2606.24814
"""
from __future__ import annotations

import base64
import io
import json
import math
import os
import re
import tarfile
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

DATASET_URL = (
    "https://radar.kit.edu/radar-backend/archives/"
    "qx7b62vnbercxzj9/versions/1/content"
)


# --------------------------------------------------------------------------
# dataset download / loading
# --------------------------------------------------------------------------
def ensure_dataset(root: str | os.PathLike, url: str = DATASET_URL) -> Path:
    """Download + unpack the RADAR archive and return `<root>/frames`."""
    root = Path(root).expanduser().resolve()
    frames = root / "frames"
    if frames.is_dir():
        return frames

    root.mkdir(parents=True, exist_ok=True)
    tar_path = root / "dataset.tar"
    if not tar_path.exists():
        print(f"Downloading {url} -> {tar_path} (77 MB)...")
        urllib.request.urlretrieve(url, tar_path)

    extract_dir = root / "archive"
    extract_dir.mkdir(exist_ok=True)
    with tarfile.open(tar_path) as tf:
        tf.extractall(extract_dir)

    inner_zips = list(extract_dir.rglob("dataset.zip"))
    if not inner_zips:
        raise FileNotFoundError(f"dataset.zip not found under {extract_dir}")
    with zipfile.ZipFile(inner_zips[0]) as zf:
        zf.extractall(root)

    inner = root / "dataset"
    if (inner / "frames").is_dir():
        return inner / "frames"
    matches = list(root.rglob("frames"))
    if not matches:
        raise FileNotFoundError(f"frames/ not found after unpacking under {root}")
    return matches[0]


def load_json_instances(path: Path) -> tuple[list | None, str | None]:
    """Load an instance file; the official archive has two truncated files."""
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        if not isinstance(data, list):
            return None, "root is not a list"
        return data, None
    except Exception as exc:  # noqa: BLE001 - report malformed archive files
        return None, f"{type(exc).__name__}: {exc}"


def load_frame(frame_dir: Path) -> dict:
    """Read one frame, tolerate truncated GT files, and attach instance hits.

    The laser.json points carry `u,v` in the same 768x480 image plane as the
    instance masks, so a laser point belongs to an instance iff its (u,v) is
    inside that instance's pixel list. This is the point-to-pixel link from the
    dataset README; it lets us compute ground-truth object range without camera
    intrinsics.
    """
    frame_dir = Path(frame_dir)
    image = Image.open(frame_dir / "undistorted_image.png").convert("RGB")
    with open(frame_dir / "laser.json", "r", encoding="utf-8") as fh:
        laser = json.load(fh)["points"]

    gt, err_gt = load_json_instances(frame_dir / "sam1_gt_instances.json")
    sam, err_sam = load_json_instances(frame_dir / "sam1_fine_fused_instances.json")

    # (u, v) may repeat for fused scanners; keep every point.
    by_pixel: dict[tuple[int, int], list[dict]] = {}
    for p in laser:
        by_pixel.setdefault((int(p["u"]), int(p["v"])), []).append(p)

    objects = []
    for inst_idx, inst in enumerate(gt or []):
        pix_list = inst.get("pixels") or []
        pixel_set = {(int(u), int(v)) for u, v in pix_list}
        hits = []
        for key, pts in by_pixel.items():
            if key in pixel_set:
                hits.extend(pts)
        if not pix_list:
            continue
        us = [int(u) for u, _ in pix_list]
        vs = [int(v) for _, v in pix_list]
        ranges = [math.hypot(float(p["x"]), float(p["y"])) for p in hits]
        angles = [math.degrees(math.atan2(float(p["y"]), float(p["x"]))) for p in hits]
        # circular mean of bearings
        if angles:
            rad = np.radians(angles)
            bearing = float(
                math.degrees(
                    math.atan2(float(np.sin(rad).mean()), float(np.cos(rad).mean()))
                )
            )
        else:
            bearing = None
        objects.append(
            {
                "inst_idx": inst_idx,
                "n_pixels": len(pix_list),
                "pixel_set": pixel_set,
                "bbox_xyxy": [min(us), min(vs), max(us), max(vs)],
                "n_laser_hits": len(hits),
                "gt_distance_m": float(np.median(ranges)) if ranges else None,
                "gt_bearing_deg": bearing,
                "laser_hits": hits,
            }
        )

    return {
        "image": image,
        "laser": laser,
        "gt_instances": gt,
        "gt_error": err_gt,
        "sam_instances": sam,
        "sam_error": err_sam,
        "objects": objects,
    }


# --------------------------------------------------------------------------
# visualisations
# --------------------------------------------------------------------------
def _font(size: int = 12):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def rgb_with_highlight(image: Image.Image, pixel_set: set[tuple[int, int]]) -> Image.Image:
    """Overlay the target mask in green (as in the KIT composite input)."""
    arr = np.array(image.convert("RGB")).astype(np.float32)
    h, w, _ = arr.shape
    mask = np.zeros((h, w), dtype=bool)
    if pixel_set:
        pts = np.array(list(pixel_set), dtype=int)
        valid = (pts[:, 0] >= 0) & (pts[:, 0] < w) & (pts[:, 1] >= 0) & (pts[:, 1] < h)
        pts = pts[valid]
        if len(pts):
            mask[pts[:, 1], pts[:, 0]] = True
    green = np.array([0.0, 220.0, 60.0], dtype=np.float32)
    arr[mask] = 0.45 * arr[mask] + 0.55 * green
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")


def _hit_flags(points: list[dict], pixel_set: set[tuple[int, int]]) -> list[bool]:
    return [(int(p["u"]), int(p["v"])) in pixel_set for p in points]


def render_bev(
    points: list[dict],
    target_pixel_set: set[tuple[int, int]],
    max_range_m: float = 8.0,
    size: int = 256,
    image: Image.Image | None = None,
) -> Image.Image:
    """Top-down occupancy: robot at centre, forward = up, rings every 1 m.

    Target returns (mask ∩ laser) are green, all other returns grey.
    """
    canvas = image or Image.new("RGB", (size, size), "white")
    draw = ImageDraw.Draw(canvas)
    font = _font(11)
    margin = 18
    scale = (size / 2 - margin) / max_range_m
    cx = cy = size / 2

    # rings + labels
    for r in range(1, int(max_range_m) + 1):
        rr = r * scale
        draw.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], outline=(200, 200, 200))
        draw.text((cx + rr * 0.7 + 2, cy - rr * 0.7 - 10), f"{r}m", fill=(120, 120, 120), font=font)
    draw.line([cx, margin - 6, cx, cy], fill=(170, 170, 170))
    draw.line([margin - 6, cy, size - margin + 6, cy], fill=(170, 170, 170))
    draw.text((cx + 3, margin - 8), "fwd", fill=(120, 120, 120), font=font)
    draw.text((2, cy - 18), "left", fill=(120, 120, 120), font=font)

    flags = _hit_flags(points, target_pixel_set)
    for p, is_target in zip(points, flags):
        x, y = float(p["x"]), float(p["y"])
        r = math.hypot(x, y)
        if r > max_range_m:
            continue
        col = cx - y * scale  # +y is robot-left -> image-left
        row = cy - x * scale  # +x is forward -> image-up
        colour = (0, 190, 40) if is_target else (90, 90, 90)
        rad = 3 if is_target else 2
        draw.ellipse([col - rad, row - rad, col + rad, row + rad], fill=colour)

    # robot
    draw.ellipse([cx - 4, cy - 4, cx + 4, cy + 4], fill=(30, 80, 220))

    # target range annotation in the corner? do NOT print the number (leak);
    # only the colour legend.
    draw.rectangle([4, size - 18, size - 4, size - 2], fill=(255, 255, 255))
    draw.text((6, size - 16), "green = highlighted object returns", fill=(0, 120, 30), font=font)
    return canvas


def render_range_image(
    points: list[dict],
    target_pixel_set: set[tuple[int, int]],
    max_range_m: float = 8.0,
    width: int = 512,
    height: int = 256,
    image: Image.Image | None = None,
) -> Image.Image:
    """Range-vs-azimuth plot: x = azimuth (-180..180 deg), y = range (0..max).

    Horizontal grid lines are drawn and labelled every 1 m (major every 2 m).
    """
    canvas = image or Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    font = _font(11)
    left = 36
    bottom = height - 22
    top = 10
    right = width - 8

    def to_px(angle_deg: float, r: float) -> tuple[float, float]:
        x = left + (angle_deg + 180.0) / 360.0 * (right - left)
        y = bottom - (min(max(r, 0.0), max_range_m) / max_range_m) * (bottom - top)
        return x, y

    for r in range(0, int(max_range_m) + 1):
        _, y = to_px(0, r)
        draw.line([left, y, right, y], fill=(200, 200, 200))
        if r % 2 == 0:
            draw.text((4, y - 6), f"{r}m", fill=(90, 90, 90), font=font)
    for ang in (-180, -90, 0, 90, 180):
        x, _ = to_px(ang, 0)
        draw.line([x, top, x, bottom], fill=(225, 225, 225))
        draw.text((x - 10 if ang != 0 else x + 2, bottom + 4), f"{ang}", fill=(90, 90, 90), font=font)
    draw.text((left + 4, 2), "range plot: x = azimuth deg (0 = forward), y = range (m)", fill=(70, 70, 70), font=font)

    flags = _hit_flags(points, target_pixel_set)
    for p, is_target in zip(points, flags):
        x, y = float(p["x"]), float(p["y"])
        r = math.hypot(x, y)
        if r > max_range_m:
            continue
        ang = math.degrees(math.atan2(y, x))
        px, py = to_px(ang, r)
        colour = (0, 190, 40) if is_target else (90, 90, 90)
        rad = 3 if is_target else 2
        draw.ellipse([px - rad, py - rad, px + rad, py + rad], fill=colour)

    draw.rectangle([left + 2, bottom - 16, left + 220, bottom - 2], fill=(255, 255, 255))
    draw.text((left + 4, bottom - 15), "green = highlighted object returns", fill=(0, 120, 30), font=font)
    return canvas


def lidar_tokens(
    points: list[dict],
    target_pixel_set: set[tuple[int, int]],
    n_sectors: int = 12,
    max_range_m: float = 8.0,
) -> str:
    """Compact textual LiDAR tokens: one line per angular sector.

    `closest_obstacle_m` = minimum range of any return in the sector.
    `target_range_m` = median range of returns on the highlighted object in
    that sector (null if none). angle_deg uses 0 = forward, range -180..180.
    """
    sector_w = 360.0 / n_sectors
    rows = []
    flags = _hit_flags(points, target_pixel_set)
    for s in range(n_sectors):
        a0 = -180.0 + s * sector_w
        a1 = a0 + sector_w
        all_r, tgt_r = [], []
        for p, is_t in zip(points, flags):
            x, y = float(p["x"]), float(p["y"])
            r = math.hypot(x, y)
            if r > max_range_m:
                continue
            ang = math.degrees(math.atan2(y, x))
            # sector s covers [a0, a1); handle the wrapped +180 edge
            if a0 <= ang < a1 or (s == n_sectors - 1 and ang == 180.0):
                all_r.append(r)
                if is_t:
                    tgt_r.append(r)
        rows.append(
            {
                "sector": s,
                "angle_deg": [round(a0, 1), round(a1, 1)],
                "closest_obstacle_m": round(min(all_r), 2) if all_r else None,
                "target_range_m": round(float(np.median(tgt_r)), 2) if tgt_r else None,
            }
        )
    return json.dumps(rows, separators=(",", ":"))


def fit_pixel_to_angle(laser: list[dict]) -> tuple[float, float] | None:
    """Fit theta = slope * u + intercept from laser point correspondences.

    The dataset gives (u,v) <-> (x,y) per return, so a simple least-squares
    fit recovers the camera horizontal mapping without intrinsics exposed.
    """
    if len(laser) < 2:
        return None
    u = np.array([float(p["u"]) for p in laser])
    theta = np.array([math.atan2(float(p["y"]), float(p["x"])) for p in laser])
    if np.ptp(u) < 1e-6:
        return None
    A = np.vstack([u, np.ones_like(u)]).T
    coef, *_ = np.linalg.lstsq(A, theta, rcond=None)
    return float(coef[0]), float(coef[1])


def bbox_angular_baseline(
    laser: list[dict],
    bbox_xyxy: list[int],
    slope: float,
    intercept: float,
    max_range_m: float = 8.0,
) -> float | None:
    """ViLaR-IMO-style geometric fusion: all returns inside the bbox angle
    (not just exact mask pixels), take median range. Returns None if empty."""
    x1, _y1, x2, _y2 = bbox_xyxy
    a1 = slope * x1 + intercept
    a2 = slope * x2 + intercept
    if a1 > a2:
        a1, a2 = a2, a1
    selected = []
    for p in laser:
        x, y = float(p["x"]), float(p["y"])
        r = math.hypot(x, y)
        if r > max_range_m:
            continue
        ang = math.atan2(y, x)
        if a1 <= ang <= a2:
            selected.append(r)
    return float(np.median(selected)) if selected else None


# --------------------------------------------------------------------------
# VLM backends
# --------------------------------------------------------------------------
def ollama_models(host: str = "http://127.0.0.1:11434", timeout_s: float = 5.0) -> list[str]:
    try:
        with urllib.request.urlopen(f"{host.rstrip('/')}/api/tags", timeout=timeout_s) as r:
            data = json.load(r)
        return [m.get("name", "") for m in data.get("models", [])]
    except Exception:  # noqa: BLE001
        return []


def _b64_png(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def ollama_chat(
    host: str,
    model: str,
    prompt: str,
    images: list[Image.Image] | None = None,
    temperature: float = 0.0,
    timeout_s: float = 180.0,
) -> str:
    """Call Ollama /api/chat (non-streaming) and return assistant text."""
    payload = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": prompt,
                "images": [_b64_png(im) for im in (images or [])],
            }
        ],
        "stream": False,
        "options": {"temperature": temperature},
    }
    req = urllib.request.Request(
        f"{host.rstrip('/')}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            data = json.load(resp)
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "replace")[:500]
        raise RuntimeError(f"Ollama HTTP {exc.code}: {body}") from exc
    return data.get("message", {}).get("content", "")


def parse_distance_json(text: str) -> float | None:
    """Extract {"distance_m": ...} from a model response (tolerates fences)."""
    if not text:
        return None
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE | re.MULTILINE)
    candidates = [cleaned]
    m = re.search(r"\{.*?\}", cleaned, flags=re.DOTALL)
    if m:
        candidates.append(m.group(0))
    for cand in candidates:
        try:
            obj = json.loads(cand)
        except Exception:  # noqa: BLE001
            continue
        if isinstance(obj, dict) and "distance_m" in obj:
            val = obj["distance_m"]
            if val is None:
                return None
            try:
                return float(val)
            except (TypeError, ValueError):
                return None
    return None


_HF_CACHE: dict = {}


def hf_chat(
    model_id: str,
    prompt: str,
    images: list[Image.Image] | None = None,
    max_new_tokens: int = 64,
    device: str | None = None,
    local_files_only: bool = True,
) -> str:
    """Local HuggingFace VLM (e.g. SmolVLM2-500M) chat call, cached model."""
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    if model_id not in _HF_CACHE:
        device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        processor = AutoProcessor.from_pretrained(model_id, local_files_only=local_files_only)
        model = (
            AutoModelForImageTextToText.from_pretrained(model_id, local_files_only=local_files_only)
            .to(device)
            .eval()
        )
        _HF_CACHE[model_id] = (processor, model, device)
    processor, model, device = _HF_CACHE[model_id]

    content = [{"type": "image"} for _ in (images or [])]
    content.append({"type": "text", "text": prompt})
    messages = [{"role": "user", "content": content}]
    text = processor.apply_chat_template(messages, add_generation_prompt=True)
    inputs = processor(text=text, images=images or None, return_tensors="pt").to(device)
    prompt_len = inputs["input_ids"].shape[1]
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )
    return processor.batch_decode(out[:, prompt_len:], skip_special_tokens=True)[0]


def build_prompt(fmt: str, tokens_text: str | None = None, max_range_m: float = 8.0) -> str:
    base = (
        "You are a robot perception assistant. You see an RGB camera image with "
        "the target object highlighted in green. Estimate the distance in meters "
        "from the robot/LiDAR origin to the highlighted object.\n"
    )
    if fmt == "rgb_only":
        base += "Only the RGB image is provided.\n"
    elif fmt == "bev":
        base += (
            "The second image is a top-down (bird's-eye-view) 2D LiDAR map: the robot "
            "is the blue dot at the centre, forward is up, each grey ring is 1 m, and "
            "green dots are laser returns on the highlighted object.\n"
        )
    elif fmt == "range_image":
        base += (
            "The second image is a LiDAR range plot: x-axis is azimuth in degrees "
            "(0 = forward), y-axis is range in meters (grid lines every 1 m, labels "
            "every 2 m), green dots are laser returns on the highlighted object.\n"
        )
    elif fmt == "lidar_tokens":
        base += (
            "LiDAR tokens: one JSON object per 30-degree sector. `closest_obstacle_m` "
            "is the nearest return in the sector; `target_range_m` is the median range "
            "of returns on the highlighted object in that sector (null if none). "
            f"Ranges are in meters, max plotted range {max_range_m:.0f} m.\n"
        )
        if tokens_text:
            base += f"LiDAR tokens:\n{tokens_text}\n"
    else:
        raise ValueError(f"unknown format {fmt!r}")
    base += (
        "Use the LiDAR data when it is available. If the distance cannot be estimated, "
        "return null. Reply with ONLY a JSON object, no prose:\n"
        '{"distance_m": <number in meters or null>}'
    )
    return base


# --------------------------------------------------------------------------
# experiment loop
# --------------------------------------------------------------------------
def iter_eval_objects(frames_dir: Path, max_objects: int, min_laser_hits: int):
    """Yield (frame_name, object_record) for objects with enough LiDAR hits."""
    count = 0
    for frame_dir in sorted(Path(frames_dir).iterdir()):
        if not frame_dir.is_dir():
            continue
        frame = load_frame(frame_dir)
        for obj in frame["objects"]:
            if obj["n_laser_hits"] < min_laser_hits or obj["gt_distance_m"] is None:
                continue
            yield frame_dir.name, frame, obj
            count += 1
            if max_objects and count >= max_objects:
                return


def run_benchmark(
    frames_dir: Path,
    vlm_host: str,
    vlm_model: str,
    formats: list[str],
    max_objects: int = 24,
    min_laser_hits: int = 5,
    max_range_m: float = 8.0,
    temperature: float = 0.0,
    timeout_s: float = 180.0,
    output_dir: Path | None = None,
    backend: str = "ollama",
    max_new_tokens: int = 64,
    local_files_only: bool = True,
) -> list[dict]:
    """Run the VLM distance-estimation benchmark and save results.json."""
    output_dir = Path(output_dir or "outputs")
    output_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict] = []

    for frame_name, frame, obj in iter_eval_objects(frames_dir, max_objects, min_laser_hits):
        target_set = obj["pixel_set"]
        rgb = rgb_with_highlight(frame["image"], target_set)
        # cache rendered inputs per format
        images_by_fmt: dict[str, list[Image.Image]] = {}
        tokens_by_fmt: dict[str, str | None] = {}
        for fmt in formats:
            if fmt == "rgb_only":
                images_by_fmt[fmt] = [rgb]
            elif fmt == "bev":
                images_by_fmt[fmt] = [
                    rgb,
                    render_bev(frame["laser"], target_set, max_range_m=max_range_m),
                ]
            elif fmt == "range_image":
                images_by_fmt[fmt] = [
                    rgb,
                    render_range_image(frame["laser"], target_set, max_range_m=max_range_m),
                ]
            elif fmt == "lidar_tokens":
                tokens_by_fmt[fmt] = lidar_tokens(
                    frame["laser"], target_set, max_range_m=max_range_m
                )
                images_by_fmt[fmt] = [rgb]
            else:
                raise ValueError(f"unknown format {fmt!r}")

        for fmt in formats:
            if output_dir is not None:
                # persist one sample per frame/object for inspection
                safe = f"f{frame_name}_i{obj['inst_idx']:02d}"
                Image.fromarray(
                    np.concatenate(
                        [np.array(im.resize((384, 240))) for im in images_by_fmt[fmt]],
                        axis=1,
                    )
                ).save(output_dir / f"{safe}_{fmt}.png")
                if tokens_by_fmt.get(fmt):
                    (output_dir / f"{safe}_{fmt}.txt").write_text(
                        tokens_by_fmt[fmt], encoding="utf-8"
                    )

            prompt = build_prompt(fmt, tokens_by_fmt.get(fmt), max_range_m=max_range_m)
            t0 = time.perf_counter()
            error = None
            raw = ""
            try:
                if backend == "hf":
                    raw = hf_chat(
                        vlm_model, prompt, images_by_fmt[fmt],
                        max_new_tokens=max_new_tokens,
                        local_files_only=local_files_only,
                    )
                else:
                    raw = ollama_chat(
                        vlm_host,
                        vlm_model,
                        prompt,
                        images_by_fmt[fmt],
                        temperature=temperature,
                        timeout_s=timeout_s,
                    )
                pred = parse_distance_json(raw)
            except Exception as exc:  # noqa: BLE001
                error = f"{type(exc).__name__}: {exc}"
                pred = None
            latency_ms = (time.perf_counter() - t0) * 1000.0
            gt = obj["gt_distance_m"]
            abs_err = abs(pred - gt) if pred is not None else None
            results.append(
                {
                    "frame": frame_name,
                    "inst_idx": obj["inst_idx"],
                    "format": fmt,
                    "gt_distance_m": gt,
                    "pred_distance_m": pred,
                    "abs_error_m": abs_err,
                    "latency_ms": latency_ms,
                    "raw": raw,
                    "error": error,
                }
            )
            print(
                f"{frame_name}/i{obj['inst_idx']:02d} {fmt:12s} gt={gt:.2f}m "
                f"pred={pred if pred is None else round(pred, 2)} err={abs_err} "
                f"{latency_ms:.0f}ms"
            )

    with open(output_dir / "results.json", "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
    return results


def evaluate_geometric_baseline(
    frames_dir: Path,
    max_objects: int = 24,
    min_laser_hits: int = 5,
    max_range_m: float = 8.0,
) -> dict:
    """Distance MAE of the training-free bbox-angle + median-range baseline."""
    rows = []
    for frame_name, frame, obj in iter_eval_objects(frames_dir, max_objects, min_laser_hits):
        coef = fit_pixel_to_angle(frame["laser"])
        pred = (
            bbox_angular_baseline(
                frame["laser"], obj["bbox_xyxy"], coef[0], coef[1], max_range_m
            )
            if coef
            else None
        )
        gt = obj["gt_distance_m"]
        rows.append(
            {
                "frame": frame_name,
                "inst_idx": obj["inst_idx"],
                "gt_distance_m": gt,
                "pred_distance_m": pred,
                "abs_error_m": abs(pred - gt) if pred is not None else None,
            }
        )
    valid = [r for r in rows if r["abs_error_m"] is not None]
    errs = [r["abs_error_m"] for r in valid]
    return {
        "n": len(rows),
        "valid": len(valid),
        "valid_rate": len(valid) / len(rows) if rows else 0.0,
        "mae_m": float(np.mean(errs)) if errs else None,
        "median_ae_m": float(np.median(errs)) if errs else None,
        "rows": rows,
    }


def summarize(results: list[dict]) -> dict[str, dict]:
    """Aggregate MAE, valid rate and latency per format."""
    summary: dict[str, dict] = {}
    for fmt in sorted({r["format"] for r in results}):
        rows = [r for r in results if r["format"] == fmt]
        valid = [r for r in rows if r["pred_distance_m"] is not None]
        errs = [r["abs_error_m"] for r in valid if r["abs_error_m"] is not None]
        # SpatialVLM (CVPR 2024) quantitative metric: answer within 0.5x..2x of GT
        in_range = [
            r for r in valid
            if r["gt_distance_m"] and r["gt_distance_m"] > 0
            and 0.5 * r["gt_distance_m"] <= r["pred_distance_m"] <= 2.0 * r["gt_distance_m"]
        ]
        summary[fmt] = {
            "n": len(rows),
            "valid": len(valid),
            "valid_rate": len(valid) / len(rows) if rows else 0.0,
            "within_0_5x_2x": len(in_range) / len(valid) if valid else 0.0,
            "mae_m": float(np.mean(errs)) if errs else None,
            "median_ae_m": float(np.median(errs)) if errs else None,
            "mean_latency_ms": float(np.mean([r["latency_ms"] for r in rows])) if rows else None,
        }
    return summary
