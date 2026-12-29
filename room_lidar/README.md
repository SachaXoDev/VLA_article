# First experiment: virtual LiDAR in one ReplicaCAD apartment (portable bundle)

Self-contained bundle: no ReplicaCAD download needed.

## Files

| File | What it is |
|---|---|
| `apt_0_scene.ply` | combined geometry of ReplicaCAD `apt_0`: stage + 113 furniture instances in one mesh |
| `apt_0_face_owner.npy` | `int32` owner id per triangle (same face order as `apt_0_scene.ply`) |
| `apt_0_owner_names.json` | owner id → class name (`stage`, `table_02`, `wall_cabinet_02`, …) |
| `apt_0_scan_config.json` | sensor pose `[-1.33, 1.0, 2.38]` and scan params |
| `room_scan_open3d.py` | **recommended**: Open3D `RaycastingScene.cast_rays`, first hit per ray |
| `room_scan.py` | fallback on `trimesh` + `rtree`; same results; can rebuild from ReplicaCAD folder |
| `out/` | `fig1_room_sensor.png`, `fig1b_room_sensor_annotated.png`, `fig2_scan.png`, `scan_apt_0.npz`, `hidden_apt_0.npz` |

Geometry source: [ai-habitat/ReplicaCAD_dataset](https://huggingface.co/datasets/ai-habitat/ReplicaCAD_dataset) (CC BY 4.0), recreated FRL apartment from [Replica](https://arxiv.org/abs/1906.05797) (Straub et al., arXiv:1906.05797). Method: [LiDARsim](https://arxiv.org/abs/2006.09348) principle (first ray hit). PDFs: `../articles/`.

## Run

```bash
cd room_lidar
brew install libusb        # needed by open3d dylib on Apple Silicon
python3 -m venv .venv && source .venv/bin/activate
pip install numpy open3d matplotlib
python room_scan_open3d.py
```

Fallback without Open3D:

```bash
pip install numpy trimesh rtree matplotlib
python room_scan.py --scene apt_0
```

Change pose/rays:

```bash
python room_scan_open3d.py --sensor -1.33 1.0 2.38 --max-range 8.0
```

## Chosen scan pose

- sensor: `(-1.33, 1.0, 2.38)` m (y up), free space;
- 360 azimuth × 12 elevations (-35°…+20°), max range 8 m; first hit;
- returns: **4203**, range min/median/max = **0.578 / 1.976 / 7.913 m**;
- table legs visible: `table_02` 139 returns (y 0.28…1.18 m), `table_01` 27 returns;
- `chair_04` 41 returns; `sofa` 22; `wall_cabinet_01` 5;
- occluded stage surfaces: **479** (wall 352, floor 127); by occluder:
  table_02 139, chair_04 32, bin_02 29, plate_02 28, indoor_plant_02 24, table_01 24,
  sofa 22, small_appliance_01 20, lamp_02 17, monitor 17.

## Outputs

- `fig1_room_sensor.png` — room geometry + LiDAR pose (3D + top view);
- `fig1b_room_sensor_annotated.png` — top view with furniture labels + LiDAR star;
- `fig2_scan.png` — point cloud (3D + top view; colour = range; red × = hidden wall);
- `scan_apt_0.npz` — `sensor`, `points` (N,3), `distances`, `owners`, `owner_names`;
- `hidden_apt_0.npz` — hidden stage points.
