#!/usr/bin/env python3
"""Static viewer server + /api/scan endpoint for interactive LiDAR placement."""
from __future__ import annotations

import json
import os
import sys
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import open3d as o3d

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
SCENE_DIR = ROOT.parent / "room_lidar"
sys.path.insert(0, str(SCENE_DIR))
import room_scan_open3d as R  # noqa: E402

print("loading apt_0 scene...", flush=True)
(legacy, faces, face_owner, owner_names, scene, stage_scene, stage_legacy) = R.load_bundle(
    SCENE_DIR / "apt_0_scene.ply",
    SCENE_DIR / "apt_0_face_owner.npy",
    SCENE_DIR / "apt_0_owner_names.json",
)
print("scene loaded:", len(faces), "triangles", flush=True)

PALETTE = (plt.get_cmap("tab20").colors + plt.get_cmap("tab20b").colors
           + plt.get_cmap("tab20c").colors)
COLORS = {0: (0.75, 0.75, 0.75)}
for i in range(1, len(owner_names)):
    COLORS[i] = PALETTE[(i - 1) % len(PALETTE)]
COLORS_255 = {k: [int(round(c * 255)) for c in v] for k, v in COLORS.items()}

LOCK = threading.Lock()
MAX_RANGE = 8.0
AZ_STEPS = 360
ELEV_MIN, ELEV_MAX, ELEV_STEPS = -35.0, 20.0, 12


def do_scan(x: float, y: float, z: float) -> dict:
    sensor = np.array([x, y, z], dtype=float)
    rays, dirs = R.make_rays(sensor, AZ_STEPS, ELEV_MIN, ELEV_MAX, ELEV_STEPS)
    t_hit, prim, geom = R.cast(scene, rays)
    ok = (
        np.isfinite(t_hit) & (t_hit > 0) & (t_hit <= MAX_RANGE)
        & (prim >= 0) & (prim < len(face_owner))
    )
    owner_all = np.zeros(len(prim), dtype=np.int64)
    owner_all[ok] = face_owner[prim[ok]]
    pts = sensor[None, :] + dirs[ok] * t_hit[ok, None]
    owners = owner_all[ok]
    dist = t_hit[ok]
    cols = np.array([COLORS_255[int(o)] for o in owners], dtype=int)
    # counts by class for HUD
    from collections import Counter
    counts = Counter(owner_names[int(o)] for o in owners)
    return {
        "sensor": sensor.tolist(),
        "points": [[round(float(v), 3) for v in p] for p in pts],
        "colors": cols.tolist(),
        "n": int(len(pts)),
        "min_range": round(float(dist.min()), 3) if len(dist) else None,
        "max_range": round(float(dist.max()), 3) if len(dist) else None,
        "median_range": round(float(np.median(dist)), 3) if len(dist) else None,
        "top": counts.most_common(6),
    }


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT), **kwargs)

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/api/state":
            state_path = ROOT / "state.json"
            body = state_path.read_bytes() if state_path.exists() else b'{"sensor":[2.2,1.0,4.5]}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if parsed.path == "/api/history":
            hist_path = ROOT / "scan_history.jsonl"
            lines = hist_path.read_text(encoding="utf-8").splitlines()[-100:] if hist_path.exists() else []
            body = ("[" + ",".join(lines) + "]").encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if parsed.path == "/api/scan":
            q = parse_qs(parsed.query)
            try:
                x = float(q["x"][0]); y = float(q["y"][0]); z = float(q["z"][0])
            except Exception:
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"error":"x,y,z required"}')
                return
            try:
                with LOCK:
                    data = do_scan(x, y, z)
                # persist placement for later inspection
                rec = {
                    "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "sensor": data["sensor"],
                    "n": data["n"],
                    "min_range": data["min_range"],
                    "median_range": data["median_range"],
                    "max_range": data["max_range"],
                }
                with LOCK:
                    with open(ROOT / "scan_history.jsonl", "a", encoding="utf-8") as fh:
                        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    (ROOT / "state.json").write_text(
                        json.dumps({"ts": rec["ts"], "sensor": data["sensor"]},
                                   ensure_ascii=False),
                        encoding="utf-8",
                    )
                body = json.dumps(data, separators=(",", ":")).encode("utf-8")
                self.send_response(200)
            except Exception as exc:  # noqa: BLE001
                body = json.dumps({"error": f"{type(exc).__name__}: {exc}"}).encode("utf-8")
                self.send_response(500)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        super().do_GET()

    def log_message(self, *args, **kwargs):
        pass


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8765"))
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"serving on http://127.0.0.1:{port}/", flush=True)
    srv.serve_forever()
