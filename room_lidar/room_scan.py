"""Virtual LiDAR scan of one ReplicaCAD apartment from a fixed sensor pose.

ReplicaCAD: https://huggingface.co/datasets/ai-habitat/ReplicaCAD_dataset
License: CC BY 4.0.  It is an artist recreation of the scanned FRL apartment
from the Replica dataset (Straub et al., arXiv:1906.05797).

Usage:
  ~/smolvla/.venv/bin/python room_scan.py --scene apt_0 \
      --sensor -0.5 1.0 1.0 --elev-min -35 --elev-max 20 --elev-steps 12 \
      --az-steps 360 --max-range 8.0

Outputs in /tmp/room_lidar/out:
  scan_<scene>.npz            points, classes, distances
  fig1_room_sensor.png        3D room point sampling + LiDAR position
  fig2_scan.png               LiDAR point cloud (3D + top view)
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import trimesh

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

BASE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("REPLICACAD_ROOT", "/tmp/replica_cad"))
OUT = BASE / "out"


def quat_xyzw_to_mat(q):
    """ReplicaCAD scene_instance rotation is [x, y, z, w]."""
    x, y, z, w = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def load_scene(scene_name: str):
    """Load stage + all object instances of one ReplicaCAD scene.

    Returns combined trimesh, parallel owner ids, owner names, and per-object
    colours.  `face_owner[i]` maps face i of the combined mesh to an owner.
    """
    scene_cfg = json.loads((ROOT / "configs" / "scenes" / f"{scene_name}.scene_instance.json").read_text())
    stage_cfg = json.loads(
        (ROOT / "configs" / "stages" / f"{scene_cfg['stage_instance']['template_name'].split('/')[-1]}.stage_config.json").read_text()
    )
    stage_path = (ROOT / "configs" / "stages" / stage_cfg["render_asset"]).resolve()
    stage = trimesh.load(stage_path, process=False, force="mesh")
    if isinstance(stage, trimesh.Scene):
        stage = trimesh.util.concatenate(list(stage.geometry.values()))

    meshes = [stage]
    names = ["stage"]
    per_instance_names = ["stage"]

    for inst in scene_cfg.get("object_instances", []):
        template = inst["template_name"].split("/")[-1]
        obj_cfg_path = ROOT / "configs" / "objects" / f"{template}.object_config.json"
        if not obj_cfg_path.exists():
            continue
        obj_cfg = json.loads(obj_cfg_path.read_text())
        asset_path = (obj_cfg_path.parent / obj_cfg["render_asset"]).resolve()
        mesh = trimesh.load(asset_path, process=False, force="mesh")
        if isinstance(mesh, trimesh.Scene):
            mesh = trimesh.util.concatenate(list(mesh.geometry.values()))
        T = np.eye(4)
        T[:3, :3] = quat_xyzw_to_mat(inst["rotation"])
        T[:3, 3] = inst["translation"]
        mesh.apply_transform(T)
        meshes.append(mesh)
        cls = template.replace("frl_apartment_", "")
        names.append(cls)
        per_instance_names.append(cls)

    faces_per = np.array([len(m.faces) for m in meshes])
    face_owner = np.repeat(np.arange(len(meshes)), faces_per)
    combined = trimesh.util.concatenate(meshes)

    # fixed colours per owner (stage = light gray)
    colors = {}
    colors[0] = (0.75, 0.75, 0.75)
    palette = plt.get_cmap("tab20").colors + plt.get_cmap("tab20b").colors + plt.get_cmap("tab20c").colors
    for i in range(1, len(meshes)):
        colors[i] = palette[(i - 1) % len(palette)]
    return combined, face_owner, per_instance_names, colors, stage


def load_bundle(scene_file: Path, owner_npy: Path, names_json: Path):
    """Load the portable single-mesh bundle (no ReplicaCAD folder needed)."""
    combined = trimesh.load(str(scene_file), process=False, force="mesh")
    face_owner = np.load(owner_npy).astype(np.int64)
    owner_names = json.loads(Path(names_json).read_text(encoding="utf-8"))
    if len(face_owner) != len(combined.faces):
        raise SystemExit(
            f"face_owner length {len(face_owner)} != mesh faces {len(combined.faces)}"
        )
    stage = trimesh.Trimesh(
        vertices=combined.vertices,
        faces=combined.faces[face_owner == 0],
        process=False,
    )
    colors = {0: (0.75, 0.75, 0.75)}
    palette = plt.get_cmap("tab20").colors + plt.get_cmap("tab20b").colors + plt.get_cmap("tab20c").colors
    for i in range(1, len(owner_names)):
        colors[i] = palette[(i - 1) % len(palette)]
    return combined, face_owner, owner_names, colors, stage


def cast_scan(mesh, face_owner, owner_names, sensor, az_steps, elev_min, elev_max, elev_steps, max_range):
    """Cast a 3D fan of rays; return hits, distances, owners, ray directions."""
    az = np.linspace(-np.pi, np.pi, az_steps, endpoint=False)
    el = np.radians(np.linspace(elev_min, elev_max, elev_steps))
    dirs = []
    for e in el:
        for a in az:
            dirs.append([np.cos(e) * np.cos(a), np.sin(e), np.cos(e) * np.sin(a)])
    dirs = np.asarray(dirs, dtype=np.float64)
    origins = np.tile(np.asarray(sensor, dtype=np.float64), (len(dirs), 1))

    loc, ray_idx, tri_idx = mesh.ray.intersects_location(origins, dirs, multiple_hits=False)
    if len(loc) == 0:
        return {}
    dist = np.linalg.norm(loc - np.asarray(sensor), axis=1)
    keep = dist <= max_range
    loc, ray_idx, tri_idx, dist = loc[keep], ray_idx[keep], tri_idx[keep], dist[keep]
    owners = face_owner[tri_idx]
    return {
        "points": loc,
        "ray_idx": ray_idx,
        "tri_idx": tri_idx,
        "distances": dist,
        "owners": owners,
        "owner_names": owner_names,
        "directions": dirs[ray_idx],
    }


def plot_room_sensor(combined, stage, sensor, scene_name, out_path):
    """Figure 1: room geometry (left 3D, right top view) + LiDAR marker."""
    room_pts, _ = trimesh.sample.sample_surface(combined, 60000, seed=0)
    stage_pts, _ = trimesh.sample.sample_surface(stage, 40000, seed=1)
    fig = plt.figure(figsize=(14, 6.5))

    ax = fig.add_subplot(121, projection="3d")
    # walls/floor in light gray, furniture by height (clear colour scale)
    ax.scatter(stage_pts[:, 0], stage_pts[:, 2], stage_pts[:, 1], s=0.8, c="#bbbbbb", alpha=0.45, linewidths=0)
    furn = room_pts[:, 1] > 0.05
    ax.scatter(room_pts[furn, 0], room_pts[furn, 2], room_pts[furn, 1],
               s=1.6, c=room_pts[furn, 1], cmap="viridis", alpha=0.85, linewidths=0)
    ax.scatter([sensor[0]], [sensor[2]], [sensor[1]], marker="*", s=260,
               c="red", edgecolors="black", zorder=10, label="LiDAR")
    ax.set_xlabel("x, m"); ax.set_ylabel("z, m"); ax.set_zlabel("y (up), m")
    ax.set_title(f"{scene_name}: room geometry + LiDAR pose")
    ax.view_init(elev=28, azim=-55)
    ax.legend(loc="upper right")

    ax2 = fig.add_subplot(122)
    ax2.scatter(stage_pts[:, 0], stage_pts[:, 2], s=0.5, c="#cccccc", alpha=0.5, linewidths=0)
    ax2.scatter(room_pts[furn, 0], room_pts[furn, 2], s=0.8, c="#7a9bb5", alpha=0.5, linewidths=0)
    ax2.scatter([sensor[0]], [sensor[2]], marker="*", s=260, c="red", edgecolors="black", zorder=10)
    ax2.set_aspect("equal")
    ax2.set_xlabel("x, m"); ax2.set_ylabel("z, m")
    ax2.set_title(f"{scene_name}: top view, LiDAR = red star")
    ax2.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def compute_hidden(scan, stage, owner_names, sensor, margin=0.15):
    """Find surfaces hidden behind occluders: same rays, stage-only mesh.

    For each return on an object, cast the same ray against the stage alone;
    if it hits the stage farther than the object, that stage patch is hidden
    by the object. Returns hidden points and a per-occluder count.
    """
    origins = np.tile(np.asarray(sensor, dtype=float), (len(scan["directions"]), 1))
    loc_s, ray_s, _ = stage.ray.intersects_location(origins, scan["directions"], multiple_hits=False)
    stage_dist = {int(r): float(np.linalg.norm(l - sensor)) for r, l in zip(ray_s, loc_s)}
    stage_pt = {int(r): l for r, l in zip(ray_s, loc_s)}
    hidden_pts = []
    per_occluder = {}
    for i, (owner, dist) in enumerate(zip(scan["owners"], scan["distances"])):
        if owner == 0 or i not in stage_dist:
            continue
        if stage_dist[i] > dist + margin:
            hidden_pts.append(stage_pt[i])
            name = owner_names[owner]
            per_occluder[name] = per_occluder.get(name, 0) + 1
    return np.asarray(hidden_pts), per_occluder


def plot_scan(scan, sensor, owner_names, colors, scene_name, out_path, hidden_pts=None):
    """Figure 2: LiDAR point cloud (3D + top view), coloured by object."""
    pts = scan["points"]
    owners = scan["owners"]
    dist = scan["distances"]
    fig = plt.figure(figsize=(14, 6.5))

    ax = fig.add_subplot(121, projection="3d")
    # colour by owner class; legend only for the most frequent classes
    from collections import Counter
    top_owners = [o for o, _ in Counter(owners.tolist()).most_common(8)]
    for oid in np.unique(owners):
        m = owners == oid
        name = owner_names[oid]
        ax.scatter(
            pts[m, 0], pts[m, 2], pts[m, 1], s=5, color=colors[oid],
            label=name if oid in top_owners else None, linewidths=0,
        )
    if hidden_pts is not None and len(hidden_pts):
        hw = hidden_pts[hidden_pts[:, 1] > 0.2]
        if len(hw):
            ax.scatter(hw[:, 0], hw[:, 2], hw[:, 1],
                       marker="x", s=12, c="red", alpha=0.55, label="hidden wall")
    ax.scatter([sensor[0]], [sensor[2]], [sensor[1]], marker="*", s=200, c="red", edgecolors="black", zorder=10, label="LiDAR")
    ax.set_xlabel("x, m"); ax.set_ylabel("z, m"); ax.set_zlabel("y (up), m")
    ax.set_title(f"Virtual LiDAR scan from {scene_name} ({len(pts)} returns)")
    ax.view_init(elev=25, azim=-55)
    ax.legend(fontsize=7, loc="upper right")

    ax2 = fig.add_subplot(122)
    sc = ax2.scatter(pts[:, 0], pts[:, 2], c=dist, s=4, cmap="turbo")
    if hidden_pts is not None and len(hidden_pts):
        hw = hidden_pts[hidden_pts[:, 1] > 0.2]
        if len(hw):
            ax2.scatter(hw[:, 0], hw[:, 2], marker="x", s=16, c="red", alpha=0.55,
                        label="hidden wall (behind objects)")
            ax2.legend(fontsize=7, loc="upper right")
    ax2.scatter([sensor[0]], [sensor[2]], marker="*", s=200, c="red", edgecolors="black", zorder=10)
    ax2.set_aspect("equal")
    ax2.set_xlabel("x, m"); ax2.set_ylabel("z, m")
    ax2.set_title("Top view (colour = range, m)")
    ax2.grid(True, alpha=0.3)
    plt.colorbar(sc, ax=ax2, label="range, m")
    plt.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="apt_0")
    ap.add_argument("--scene-file", default=None, help="combined .ply/.glb bundle (portable mode)")
    ap.add_argument("--owner-npy", default=None)
    ap.add_argument("--owner-names", default=None)
    ap.add_argument("--sensor", nargs=3, type=float, default=[-1.33, 1.0, 2.38], help="x y z in metres (y is up)")
    ap.add_argument("--az-steps", type=int, default=360)
    ap.add_argument("--elev-min", type=float, default=-35.0)
    ap.add_argument("--elev-max", type=float, default=20.0)
    ap.add_argument("--elev-steps", type=int, default=12)
    ap.add_argument("--max-range", type=float, default=8.0)
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    # Portable mode: use the shipped single-mesh bundle if present.
    scene_file = Path(args.scene_file) if args.scene_file else BASE / f"{args.scene}_scene.ply"
    owner_npy = Path(args.owner_npy) if args.owner_npy else BASE / f"{args.scene}_face_owner.npy"
    owner_names_path = Path(args.owner_names) if args.owner_names else BASE / f"{args.scene}_owner_names.json"
    if scene_file.exists() and owner_npy.exists() and owner_names_path.exists():
        print(f"loading bundle: {scene_file}")
        combined, face_owner, owner_names, colors, stage = load_bundle(
            scene_file, owner_npy, owner_names_path
        )
    else:
        print(f"loading from ReplicaCAD: {ROOT} ({args.scene})")
        combined, face_owner, owner_names, colors, stage = load_scene(args.scene)
    sensor = np.array(args.sensor, dtype=float)
    # sanity: sensor must be inside apartment bounds
    b = combined.bounds
    if not (b[0] <= sensor).all() or not (sensor <= b[1]).all():
        raise SystemExit(f"sensor {sensor} outside scene bounds {b.tolist()}")

    scan = cast_scan(
        combined, face_owner, owner_names, sensor,
        args.az_steps, args.elev_min, args.elev_max, args.elev_steps, args.max_range,
    )
    if not scan:
        raise SystemExit("no returns")

    np.savez_compressed(
        OUT / f"scan_{args.scene}.npz",
        sensor=sensor,
        points=scan["points"],
        distances=scan["distances"],
        owners=scan["owners"],
        owner_names=np.array(owner_names, dtype=object),
    )

    # stats: which objects / how many returns, and table/wardrobe hits
    from collections import Counter
    cnt = Counter(owner_names[o] for o in scan["owners"])
    print(f"scene: {args.scene}; sensor: {sensor.tolist()}; rays={args.az_steps * args.elev_steps}")
    print(f"returns: {len(scan['points'])}; range min/median/max = "
          f"{scan['distances'].min():.2f}/{np.median(scan['distances']):.2f}/{scan['distances'].max():.2f} m")
    print("top classes by returns:")
    for name, n in cnt.most_common(15):
        print(f"  {name:24s} {n}")
    for key in ("table_01", "table_02", "table_03", "wall_cabinet_02", "wall_cabinet_01"):
        print(f"  hits {key}: {cnt.get(key, 0)}")

    hidden_pts, hidden_by = compute_hidden(scan, stage, owner_names, sensor)
    n_wall = int((hidden_pts[:, 1] > 0.2).sum()) if len(hidden_pts) else 0
    print(f"hidden stage surfaces: total={len(hidden_pts)} (wall={n_wall}, floor={len(hidden_pts) - n_wall})")
    print("occluded returns by object (top):", sorted(hidden_by.items(), key=lambda kv: -kv[1])[:10])
    if len(hidden_pts):
        np.savez_compressed(OUT / f"hidden_{args.scene}.npz", points=hidden_pts)

    plot_room_sensor(combined, stage, sensor, args.scene, OUT / "fig1_room_sensor.png")
    plot_scan(scan, sensor, owner_names, colors, args.scene, OUT / "fig2_scan.png", hidden_pts=hidden_pts)
    print("saved:", OUT / "fig1_room_sensor.png", OUT / "fig2_scan.png", OUT / f"scan_{args.scene}.npz")


if __name__ == "__main__":
    main()
