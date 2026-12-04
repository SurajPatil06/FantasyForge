
import numpy as np
import trimesh

from pathlib import Path


# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

RAW_DIR = ROOT / "dataset" / "raw"
VOXEL_DIR = ROOT / "dataset" / "voxels"

VOXEL_RESOLUTION = 32

VOXEL_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# VOXELIZATION
# ==========================================

def voxelize_mesh(mesh_path):

    mesh = trimesh.load(
        mesh_path,
        force="mesh"
    )

    if not isinstance(mesh, trimesh.Trimesh):
        raise ValueError("Invalid mesh")

    if len(mesh.vertices) == 0:
        raise ValueError("Mesh has no vertices")

    # Center the mesh
    bounds = mesh.bounds
    center = (bounds[0] + bounds[1]) / 2

    mesh.vertices -= center

    # Normalize largest dimension
    extent = mesh.extents
    largest_dimension = np.max(extent)

    if largest_dimension <= 0:
        raise ValueError("Invalid mesh dimensions")

    mesh.vertices /= largest_dimension

    # Voxelize
    pitch = 1.0 / VOXEL_RESOLUTION

    voxel_grid = mesh.voxelized(
        pitch=pitch
    )

    # Fill interior
    voxel_grid = voxel_grid.fill()

    # Convert to dense array
    matrix = voxel_grid.matrix.astype(np.uint8)

    # Center into fixed 32x32x32 grid
    final_grid = np.zeros(
        (
            VOXEL_RESOLUTION,
            VOXEL_RESOLUTION,
            VOXEL_RESOLUTION
        ),
        dtype=np.uint8
    )

    shape = np.array(matrix.shape)

    # Crop if required
    if np.any(shape > VOXEL_RESOLUTION):

        start = np.maximum(
            (shape - VOXEL_RESOLUTION) // 2,
            0
        )

        matrix = matrix[
            start[0]:start[0] + VOXEL_RESOLUTION,
            start[1]:start[1] + VOXEL_RESOLUTION,
            start[2]:start[2] + VOXEL_RESOLUTION
        ]

    shape = np.array(matrix.shape)

    # Center inside output grid
    start = (
        VOXEL_RESOLUTION - shape
    ) // 2

    end = start + shape

    final_grid[
        start[0]:end[0],
        start[1]:end[1],
        start[2]:end[2]
    ] = matrix

    return final_grid


# ==========================================
# PROCESS DATASET
# ==========================================

def main():

    files = sorted(RAW_DIR.glob("*.ply"))

    print("Found creatures:", len(files))

    successful = 0
    failed = 0

    for index, file in enumerate(files):

        try:

            voxels = voxelize_mesh(file)

            output_path = VOXEL_DIR / (
                file.stem + ".npy"
            )

            np.save(output_path, voxels)

            successful += 1

            print(
                f"[{index + 1}/{len(files)}] "
                f"{file.name} | "
                f"Occupied: {voxels.sum()}"
            )

        except Exception as error:

            failed += 1

            print(
                f"FAILED: {file.name} | {error}"
            )

    print("\n========== VOXELIZATION RESULTS ==========")
    print("Successful:", successful)
    print("Failed:", failed)
    print("Resolution:", VOXEL_RESOLUTION)
    print("Output:", VOXEL_DIR)


if __name__ == "__main__":
    main()
