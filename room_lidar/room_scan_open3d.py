"""Virtual LiDAR scan of one held-out apartment using Open3D RaycastingScene.

Self-contained bundle: no ReplicaCAD download needed, only these files in the
same folder:
  apt_0_scene.ply             combined stage + furniture geometry (1 mesh)
  apt_0_face_owner.npy        int32 owner id per triangle (same face order)
  apt_0_owner_names.json      owner id -> object class name
  apt_0_scan_config.json      default sensor pose / scan parameters

Geometry source: ReplicaCAD apt_0 (CC BY 4.0).
Method: first hit per ray via open3d.t.geometry.RaycastingScene.cast_rays.
Hidden-stage check: cast the same rays against triangles of owner 0 (stage).

Deps: numpy, open3d, matplotlib
  pip install numpy open3d matplotlib
  # Apple Silicon: open3d dylib needs libusb from Homebrew:
  # brew install libusb

Run:
  python room_scan_open3d.py
  python room_scan_open3d.py --sensor 2.2 1.0 4.5 --max-range 8.0
"""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np
import open3d as o3d

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

BASE = Path(__file__).resolve().parent
OUT = BASE / "out"


def load_bundle(scene_file: Path, owner_npy: Path, names_json: Path):
    legacy = o3d.io.read_triangle_mesh(str(scene_file))
    if len(legacy.triangles) == 0:
        raise SystemExit(f"empty mesh: {scene_file}")
    faces = np.asarray(legacy.triangles)
    face_owner = np.load(owner_npy)
    if len(face_owner) != len(faces):
        raise SystemExit(
            f"face_owner length {len(face_owner)} != mesh faces {len(faces)}"
        )
    owner_names = json.loads(Path(names_json).read_text(encoding="utf-8"))
    mesh_t = o3d.t.geometry.TriangleMesh.from_legacy(legacy)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(mesh_t)

    # stage-only scene (owner 0) for occlusion analysis
    stage_faces = faces[face_owner == 0].astype(np.int32)
    stage_legacy = o3d.geometry.TriangleMesh(
        legacy.vertices, o3d.utility.Vector3iVector(stage_faces)
    )
    stage_t = o3d.t.geometry.TriangleMesh.from_legacy(stage_legacy)
    stage_scene = o3d.t.geometry.RaycastingScene()
    stage_scene.add_triangles(stage_t)
    return legacy, faces, face_owner, owner_names, scene, stage_scene, stage_legacy


def make_rays(sensor, az_steps, elev_min, elev_max, elev_steps):
    az = np.linspace(-np.pi, np.pi, az_steps, endpoint=False)
    el = np.radians(np.linspace(elev_min, elev_max, elev_steps))
    dirs = []
    for e in el:
        for a in az:
            dirs.append([np.cos(e) * np.cos(a), np.sin(e), np.cos(e) * np.sin(a)])
    dirs = np.asarray(dirs, dtype=np.float32)
    origins = np.tile(np.asarray(sensor, dtype=np.float32), (len(dirs), 1))
    rays = o3d.core.Tensor(
        np.hstack([origins, dirs]).astype(np.float32), dtype=o3d.core.Dtype.Float32
    )
    return rays, dirs.astype(np.float64)


def cast(scene, rays):
    ans = scene.cast_rays(rays)
    t = ans["t_hit"].numpy().astype(np.float64)
    prim = ans["primitive_ids"].numpy().astype(np.int64)
    geom = ans["geometry_ids"].numpy().astype(np.int64)
    return t, prim, geom


def plot_room(legacy, stage_legacy, sensor, scene_name, out_path):
    def sample(mesh, n, seed):
        o3d.utility.random.seed(seed)
        pc = mesh.sample_points_uniformly(number_of_points=n)
        return np.asarray(pc.points)

    room_pts = sample(legacy, 60000, 0)
    stage_pts = sample(stage_legacy, 40000, 1)
    fig = plt.figure(figsize=(14, 6.5))
    ax = fig.add_subplot(121, projection="3d")
    ax.scatter(stage_pts[:, 0], stage_pts[:, 2], stage_pts[:, 1], s=0.8,
               c="#bbbbbb", alpha=0.45, linewidths=0)
    ax.scatter(room_pts[:, 0], room_pts[:, 2], room_pts[:, 1], s=1.4,
               c=room_pts[:, 1], cmap="viridis", alpha=0.85, linewidths=0)
    ax.scatter([sensor[0]], [sensor[2]], [sensor[1]], marker="*", s=260,
               c="red", edgecolors="black", zorder=10, label="LiDAR")
    ax.set_xlabel("x, m"); ax.set_ylabel("z, m"); ax.set_zlabel("y (up), m")
    ax.set_title(f"{scene_name}: room geometry + LiDAR pose")
    ax.view_init(elev=28, azim=-55)
    ax.legend(loc="upper right")

    ax2 = fig.add_subplot(122)
    ax2.scatter(stage_pts[:, 0], stage_pts[:, 2], s=0.5, c="#cccccc", alpha=0.5, linewidths=0)
    ax2.scatter(room_pts[:, 0], room_pts[:, 2], s=0.8, c="#7a9bb5", alpha=0.5, linewidths=0)
    ax2.scatter([sensor[0]], [sensor[2]], marker="*", s=260, c="red", edgecolors="black", zorder=10)
    ax2.set_aspect("equal")
    ax2.set_xlabel("x, m"); ax2.set_ylabel("z, m")
    ax2.set_title(f"{scene_name}: top view, LiDAR = red star")
    ax2.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def plot_scan(points, owners, distances, sensor, owner_names, colors,
              scene_name, out_path, hidden_pts=None):
    fig = plt.figure(figsize=(14, 6.5))
    ax = fig.add_subplot(121, projection="3d")
    top_owners = [o for o, _ in Counter(owners.tolist()).most_common(8)]
    for oid in np.unique(owners):
        m = owners == oid
        name = owner_names[int(oid)]
        ax.scatter(points[m, 0], points[m, 2], points[m, 1], s=5,
                   color=colors[int(oid)], label=name if oid in top_owners else None,
                   linewidths=0)
    if hidden_pts is not None and len(hidden_pts):
        hw = hidden_pts[hidden_pts[:, 1] > 0.2]
        if len(hw):
            ax.scatter(hw[:, 0], hw[:, 2], hw[:, 1], marker="x", s=12,
                       c="red", alpha=0.55, label="hidden wall")
    ax.scatter([sensor[0]], [sensor[2]], [sensor[1]], marker="*", s=200,
               c="red", edgecolors="black", zorder=10, label="LiDAR")
    ax.set_xlabel("x, m"); ax.set_ylabel("z, m"); ax.set_zlabel("y (up), m")
    ax.set_title(f"Virtual LiDAR scan from {scene_name} ({len(points)} returns)")
    ax.view_init(elev=25, azim=-55)
    ax.legend(fontsize=7, loc="upper right")

    ax2 = fig.add_subplot(122)
    sc = ax2.scatter(points[:, 0], points[:, 2], c=distances, s=4, cmap="turbo")
    if hidden_pts is not None and len(hidden_pts):
        hw = hidden_pts[hidden_pts[:, 1] > 0.2]
        if len(hw):
            ax2.scatter(hw[:, 0], hw[:, 2], marker="x", s=16, c="red", alpha=0.55,
                        label="hidden wall (behind objects)")
            ax2.legend(fontsize=7, loc="upper right")
    ax2.scatter([sensor[0]], [sensor[2]], marker="*", s=200, c="red",
                edgecolors="black", zorder=10)
    ax2.set_aspect("equal")
    ax2.set_xlabel("x, m"); ax2.set_ylabel("z, m")
    ax2.set_title("Top view (colour = range, m)")
    ax2.grid(True, alpha=0.3)
    plt.colorbar(sc, ax=ax2, label="range, m")
    plt.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def main():
    cfg_path = BASE / "apt_0_scan_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}

    ap = argparse.ArgumentParser()
    ap.add_argument("--scene-file", default=str(BASE / "apt_0_scene.ply"))
    ap.add_argument("--owner-npy", default=str(BASE / "apt_0_face_owner.npy"))
    ap.add_argument("--owner-names", default=str(BASE / "apt_0_owner_names.json"))
    ap.add_argument("--scene", default=cfg.get("scene", "apt_0"))
    ap.add_argument("--sensor", nargs=3, type=float, default=cfg.get("sensor", [2.2, 1.0, 4.5]))
    ap.add_argument("--az-steps", type=int, default=cfg.get("az_steps", 360))
    ap.add_argument("--elev-min", type=float, default=cfg.get("elev_min", -35.0))
    ap.add_argument("--elev-max", type=float, default=cfg.get("elev_max", 20.0))
    ap.add_argument("--elev-steps", type=int, default=cfg.get("elev_steps", 12))
    ap.add_argument("--max-range", type=float, default=cfg.get("max_range_m", 8.0))
    ap.add_argument("--out-dir", default=str(OUT))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    legacy, faces, face_owner, owner_names, scene, stage_scene, stage_legacy = load_bundle(
        Path(args.scene_file), Path(args.owner_npy), Path(args.owner_names)
    )
    sensor = np.asarray(args.sensor, dtype=float)
    rays, dirs = make_rays(sensor, args.az_steps, args.elev_min, args.elev_max, args.elev_steps)

    t_hit, prim, geom = cast(scene, rays)
    ok = (
        np.isfinite(t_hit) & (t_hit > 0) & (t_hit <= args.max_range)
        & (prim >= 0) & (prim < len(face_owner))
    )
    owner_all = np.zeros(len(prim), dtype=np.int64)
    owner_all[ok] = face_owner[prim[ok]]
    pts = sensor[None, :] + dirs[ok] * t_hit[ok, None]
    owners = owner_all[ok]
    dist = t_hit[ok]

    # hidden stage surfaces: same rays against stage-only triangles (owner 0)
    t_stage, prim_s, _ = cast(stage_scene, rays)
    finite_stage = np.isfinite(t_stage) & (t_stage > 0)
    hidden_mask = (
        ok & (owner_all != 0) & finite_stage & (t_stage > t_hit + 0.15)
    )
    hidden_pts = (sensor[None, :] + dirs[hidden_mask] * t_stage[hidden_mask, None]) if hidden_mask.any() else np.zeros((0, 3))
    hidden_by = Counter(owner_names[int(owner_all[i])] for i in np.where(hidden_mask)[0])
    n_wall = int((hidden_pts[:, 1] > 0.2).sum()) if len(hidden_pts) else 0

    # colours per owner (same palette as trimesh script)
    colors = {0: (0.75, 0.75, 0.75)}
    palette = (plt.get_cmap("tab20").colors + plt.get_cmap("tab20b").colors
               + plt.get_cmap("tab20c").colors)
    for i in range(1, len(owner_names)):
        colors[i] = palette[(i - 1) % len(palette)]

    np.savez_compressed(
        out_dir / f"scan_{args.scene}.npz",
        sensor=sensor, points=pts, distances=dist, owners=owners,
        owner_names=np.array(owner_names, dtype=object),
    )
    if len(hidden_pts):
        np.savez_compressed(out_dir / f"hidden_{args.scene}.npz", points=hidden_pts)

    cnt = Counter(owner_names[int(o)] for o in owners)
    print(f"scene: {args.scene}; sensor: {sensor.tolist()}; rays={len(rays)}")
    print(f"returns: {len(pts)}; range min/median/max = "
          f"{dist.min():.2f}/{np.median(dist):.2f}/{dist.max():.2f} m")
    print("top classes by returns:")
    for name, n in cnt.most_common(15):
        print(f"  {name:24s} {n}")
    for key in ("table_01", "table_02", "table_03", "wall_cabinet_02", "wall_cabinet_01"):
        print(f"  hits {key}: {cnt.get(key, 0)}")
    print(f"hidden stage surfaces: total={len(hidden_pts)} (wall={n_wall}, floor={len(hidden_pts) - n_wall})")
    print("occluded returns by object (top):", sorted(hidden_by.items(), key=lambda kv: -kv[1])[:10])

    plot_room(legacy, stage_legacy, sensor, args.scene, out_dir / "fig1_room_sensor.png")
    plot_scan(pts, owners, dist, sensor, owner_names, colors, args.scene,
              out_dir / "fig2_scan.png", hidden_pts=hidden_pts)
    print("saved:", out_dir / "fig1_room_sensor.png", out_dir / "fig2_scan.png",
          out_dir / f"scan_{args.scene}.npz")


if __name__ == "__main__":
    main()
