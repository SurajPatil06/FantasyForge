
import torch
import torch.nn as nn
import numpy as np

from pathlib import Path
from torch.utils.data import DataLoader, Subset

from voxel_dataset import VoxelDataset
from voxel_model import VoxelAutoencoder


# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

VOXEL_DIR = ROOT / "dataset" / "voxels"

CHECKPOINT_DIR = ROOT / "outputs" / "checkpoints"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

CHECKPOINT_PATH = CHECKPOINT_DIR / "best_voxel_model.pth"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

LATENT_DIM = 256
BATCH_SIZE = 4
EPOCHS = 100
LEARNING_RATE = 0.0001

SEED = 42


# ==========================================
# REPRODUCIBILITY
# ==========================================

torch.manual_seed(SEED)
np.random.seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ==========================================
# DATASET
# ==========================================

print("Loading voxel datasets...")

# Training dataset uses augmentation
augmented_dataset = VoxelDataset(
    VOXEL_DIR,
    augment=True
)

# Validation dataset uses original voxel grids
original_dataset = VoxelDataset(
    VOXEL_DIR,
    augment=False
)

# Reproduce our 90/10 split
indices = np.random.default_rng(SEED).permutation(
    len(augmented_dataset)
)

split = int(0.9 * len(indices))

train_indices = indices[:split].tolist()
val_indices = indices[split:].tolist()

train_dataset = Subset(
    augmented_dataset,
    train_indices
)

val_dataset = Subset(
    original_dataset,
    val_indices
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=torch.cuda.is_available()
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=torch.cuda.is_available()
)

print("\n========== DATASET ==========")
print("Training creatures:", len(train_dataset))
print("Validation creatures:", len(val_dataset))
print("Batch size:", BATCH_SIZE)


# ==========================================
# MODEL
# ==========================================

model = VoxelAutoencoder(
    latent_dim=LATENT_DIM
).to(DEVICE)

criterion = nn.BCELoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# ==========================================
# TRAINING
# ==========================================

best_val_loss = float("inf")

if torch.cuda.is_available():
    torch.cuda.reset_peak_memory_stats(DEVICE)

print("\n========== TRAINING STARTED ==========")
print("Device:", DEVICE)

for epoch in range(EPOCHS):

    # --------------------------------------
    # TRAIN
    # --------------------------------------

    model.train()

    train_loss = 0.0

    for voxels in train_loader:

        # Autoencoder target is the same augmented input
        voxels = voxels.to(
            DEVICE,
            non_blocking=True
        )

        optimizer.zero_grad(set_to_none=True)

        reconstructed, latent = model(voxels)

        loss = criterion(
            reconstructed,
            voxels
        )

        loss.backward()

        optimizer.step()

        train_loss += loss.item()

    train_loss /= len(train_loader)

    # --------------------------------------
    # VALIDATION
    # --------------------------------------

    model.eval()

    val_loss = 0.0

    with torch.no_grad():

        for voxels in val_loader:

            voxels = voxels.to(
                DEVICE,
                non_blocking=True
            )

            reconstructed, latent = model(voxels)

            loss = criterion(
                reconstructed,
                voxels
            )

            val_loss += loss.item()

    val_loss /= len(val_loader)

    # --------------------------------------
    # SAVE BEST MODEL
    # --------------------------------------

    if val_loss < best_val_loss:

        best_val_loss = val_loss

        torch.save(
            {
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "train_loss": train_loss,
                "val_loss": val_loss,
                "latent_dim": LATENT_DIM
            },
            CHECKPOINT_PATH
        )

        saved = " | Best model saved"

    else:
        saved = ""

    print(
        f"Epoch [{epoch + 1:03d}/{EPOCHS}] "
        f"Train Loss: {train_loss:.6f} "
        f"Val Loss: {val_loss:.6f}"
        f"{saved}"
    )


# ==========================================
# FINAL RESULTS
# ==========================================

print("\n========== TRAINING COMPLETED ==========")

print("Best validation loss:", best_val_loss)
print("Checkpoint:", CHECKPOINT_PATH)

if torch.cuda.is_available():

    peak_memory = (
        torch.cuda.max_memory_allocated(DEVICE)
        / (1024 ** 3)
    )

    print(f"Peak GPU memory: {peak_memory:.2f} GB")
