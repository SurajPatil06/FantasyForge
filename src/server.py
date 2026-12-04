
import uuid
import torch
import numpy as np

from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from src.voxel_vae import VoxelVAE


# ==========================================
# CONFIGURATION
# ==========================================

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

LATENT_DIM = 256
VOXEL_SIZE = 32

CHECKPOINT_PATH = Path("outputs/checkpoints/best_voxel_vae.pth")
DATASET_DIR = Path("dataset/voxels")
OUTPUT_DIR = Path("outputs/generated")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# FASTAPI
# ==========================================

app = FastAPI(title="FantasyForge Voxel VAE Server")


# ==========================================
# LOAD VAE
# ==========================================

print("Loading FantasyForge Voxel VAE...")
print("Device:", DEVICE)

model = VoxelVAE(latent_dim=LATENT_DIM).to(DEVICE)

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE,
    weights_only=False
)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

print("Voxel VAE loaded successfully!")


# ==========================================
# REQUEST MODEL
# ==========================================

class GenerateRequest(BaseModel):
    creature_index: int = 0
    noise_strength: float = 0.3


# ==========================================
# VOXEL TO OBJ CONVERSION
# ==========================================

def voxel_to_mesh(voxel_grid, output_path):

    voxels = voxel_grid.astype(bool)

    vertices = []
    faces = []
    vertex_map = {}

    directions = [

        ((-1, 0, 0), [
            (0, 0, 0), (0, 0, 1),
            (0, 1, 1), (0, 1, 0)
        ]),

        ((1, 0, 0), [
            (1, 0, 0), (1, 1, 0),
            (1, 1, 1), (1, 0, 1)
        ]),

        ((0, -1, 0), [
            (0, 0, 0), (1, 0, 0),
            (1, 0, 1), (0, 0, 1)
        ]),

        ((0, 1, 0), [
            (0, 1, 0), (0, 1, 1),
            (1, 1, 1), (1, 1, 0)
        ]),

        ((0, 0, -1), [
            (0, 0, 0), (0, 1, 0),
            (1, 1, 0), (1, 0, 0)
        ]),

        ((0, 0, 1), [
            (0, 0, 1), (1, 0, 1),
            (1, 1, 1), (0, 1, 1)
        ])
    ]

    def get_vertex(position):

        key = tuple(position)

        if key not in vertex_map:
            vertex_map[key] = len(vertices) + 1
            vertices.append(position)

        return vertex_map[key]

    sx, sy, sz = voxels.shape

    for x in range(sx):
        for y in range(sy):
            for z in range(sz):

                if not voxels[x, y, z]:
                    continue

                for direction, corners in directions:

                    nx = x + direction[0]
                    ny = y + direction[1]
                    nz = z + direction[2]

                    # Skip internal faces
                    if (
                        0 <= nx < sx and
                        0 <= ny < sy and
                        0 <= nz < sz and
                        voxels[nx, ny, nz]
                    ):
                        continue

                    face = []

                    for cx, cy, cz in corners:

                        face.append(
                            get_vertex((
                                x + cx,
                                y + cy,
                                z + cz
                            ))
                        )

                    faces.append(face)

    if not vertices or not faces:
        raise ValueError("Generated voxel grid contains no surface!")

    vertices = np.array(vertices, dtype=np.float32)

    # Center the creature
    vertices -= np.array(
        [sx / 2, sy / 2, sz / 2],
        dtype=np.float32
    )

    # Normalize size
    vertices /= max(sx, sy, sz) / 2

    # Export OBJ
    with open(output_path, "w") as obj:

        for vertex in vertices:
            obj.write(
                f"v {vertex[0]} {vertex[1]} {vertex[2]}\n"
            )

        for face in faces:
            obj.write(
                "f " + " ".join(map(str, face)) + "\n"
            )

    return len(vertices), len(faces)


# ==========================================
# GENERATE CREATURE
# ==========================================

def generate_creature(creature_index, noise_strength):

    voxel_files = sorted(DATASET_DIR.glob("*.npy"))

    if not voxel_files:
        raise RuntimeError("No voxel dataset found!")

    if creature_index < 0 or creature_index >= len(voxel_files):
        raise ValueError("Invalid creature index!")

    dataset_path = voxel_files[creature_index]

    original = np.load(dataset_path).astype(np.float32)

    if original.shape != (VOXEL_SIZE, VOXEL_SIZE, VOXEL_SIZE):
        raise ValueError(f"Invalid voxel shape: {original.shape}")

    tensor = torch.from_numpy(original)
    tensor = tensor.unsqueeze(0).unsqueeze(0).to(DEVICE)

    # Encode and generate variation
    with torch.no_grad():

        mu, logvar = model.encoder(tensor)

        z = mu + torch.randn_like(mu) * noise_strength

        generated = model.decoder(z)

    voxel_grid = (
        generated[0, 0].cpu().numpy() > 0.5
    ).astype(np.uint8)

    # Unique output paths
    creature_id = uuid.uuid4().hex[:10]

    npy_path = OUTPUT_DIR / f"{creature_id}.npy"
    obj_path = OUTPUT_DIR / f"{creature_id}.obj"

    # Save voxel grid
    np.save(npy_path, voxel_grid)

    # Convert voxels directly to OBJ
    vertices, faces = voxel_to_mesh(
        voxel_grid,
        obj_path
    )

    print("Creature generated:", creature_id)
    print("Occupied voxels:", int(voxel_grid.sum()))
    print("Vertices:", vertices)
    print("Faces:", faces)

    return {
        "id": creature_id,
        "voxel_file": str(npy_path.resolve()),
        "mesh_file": str(obj_path.resolve()),
        "occupied_voxels": int(voxel_grid.sum()),
        "vertices": vertices,
        "triangles": faces * 2
    }


# ==========================================
# DOWNLOAD GENERATED OBJ
# ==========================================

@app.get("/generated/{creature_id}.obj")
def get_generated_mesh(creature_id: str):

    if not creature_id.isalnum():
        raise HTTPException(
            status_code=400,
            detail="Invalid creature ID"
        )

    file_path = OUTPUT_DIR / f"{creature_id}.obj"

    if not file_path.is_file():
        raise HTTPException(
            status_code=404,
            detail="Mesh not found"
        )

    return FileResponse(
        path=file_path,
        media_type="text/plain",
        filename=f"{creature_id}.obj"
    )


# ==========================================
# HOME
# ==========================================

@app.get("/")
def home():

    return {
        "project": "FantasyForge",
        "model": "Voxel VAE",
        "status": "running",
        "device": str(DEVICE)
    }


# ==========================================
# GENERATE API
# ==========================================

@app.post("/generate")
def generate(request: GenerateRequest):

    try:

        if not 0 <= request.noise_strength <= 2:
            raise ValueError(
                "Noise strength must be between 0 and 2."
            )

        result = generate_creature(
            request.creature_index,
            request.noise_strength
        )

        return {
            "success": True,
            "creature": result
        }

    except Exception as error:

        print("GENERATION ERROR:", str(error))

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )
