"""Turn init_geo.py's output into a standard COLMAP dataset folder.

init_geo.py writes cameras/images but stores points only as points3D.ply,
which COLMAP readers (OpenSplat, spirula, nerfstudio...) don't load.

usage: python scripts/export_colmap.py <scene_dir> <n_views> <out_dir>
  -> <out_dir>/images/*, <out_dir>/sparse/0/{cameras,images,points3D}.txt
"""
import shutil
import sys
from pathlib import Path

import numpy as np
from plyfile import PlyData

scene, n_views, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
sparse_in = scene / f"sparse_{n_views}" / "0"
sparse_out = out / "sparse" / "0"
sparse_out.mkdir(parents=True, exist_ok=True)
(out / "images").mkdir(parents=True, exist_ok=True)

for name in ("cameras.txt", "images.txt"):
    shutil.copy(sparse_in / name, sparse_out / name)

# copy only the images the reconstruction used
lines = [l for l in (sparse_in / "images.txt").read_text().splitlines() if l and not l.startswith("#")]
for l in lines:
    parts = l.split()
    if len(parts) >= 10:
        shutil.copy(scene / "images" / parts[9], out / "images" / parts[9])

v = PlyData.read(str(sparse_in / "points3D.ply"))["vertex"]
xyz = np.stack([v["x"], v["y"], v["z"]], 1)
rgb = np.stack([v["red"], v["green"], v["blue"]], 1).astype(int)
with open(sparse_out / "points3D.txt", "w") as f:
    f.write("# POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[]\n")
    for i, (p, c) in enumerate(zip(xyz, rgb), 1):
        f.write(f"{i} {p[0]:.6f} {p[1]:.6f} {p[2]:.6f} {c[0]} {c[1]} {c[2]} 0\n")

print(f"COLMAP dataset: {out} ({len(xyz)} points)")
