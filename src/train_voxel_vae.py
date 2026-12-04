
import torch
import torch.nn as nn
import numpy as np

from pathlib import Path
from torch.utils.data import DataLoader, Subset

from voxel_dataset import VoxelDataset
from voxel_vae import VoxelVAE


# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

VOXEL_DIR = ROOT / "dataset" / "voxels"

CHECKPOINT_DIR = ROOT / "outputs" / "checkpoints"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

CHECKPOINT_PATH = (
    CHECKPOINT_DIR / "best_voxel_vae.pth"
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

LATENT_DIM = 256
BATCH_SIZE = 4
EPOCHS = 100
LEARNING_RATE = 0.0001

BETA_MAX = 1.0
KL_WARMUP_EPOCHS = 30

SEED = 42


# ==========================================
# REPRODUCIBILITY
# ==========================================

torch.manual_seed(SEED)
np.random.seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ==========================================
# LOSS FUNCTION
# ==========================================

def vae_loss(reconstructed, target, mu, logvar, beta):

    # Calculate BCE separately for each sample
    reconstruction_loss = nn.functional.binary_cross_entropy(
        reconstructed,
        target,
        reduction="none"
    )

    reconstruction_loss = reconstruction_loss.flatten(
        start_dim=1
    ).sum(dim=1).mean()

    # KL divergence
    kl_loss = -0.5 * torch.sum(
        1 + logvar - mu.pow(2) - logvar.exp(),
        dim=1
    ).mean()

    total_loss = reconstruction_loss + beta * kl_loss

    return total_loss, reconstruction_loss, kl_loss


# ==========================================
# DATASET
# ==========================================

print("Loading voxel datasets...")

augmented_dataset = VoxelDataset(
    VOXEL_DIR,
    augment=True
)

original_dataset = VoxelDataset(
    VOXEL_DIR,
    augment=False
)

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

model = VoxelVAE(
    latent_dim=LATENT_DIM
).to(DEVICE)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

best_val_loss = float("inf")

if torch.cuda.is_available():
    torch.cuda.reset_peak_memory_stats(DEVICE)


# ==========================================
# TRAINING
# ==========================================

print("\n========== VAE TRAINING STARTED ==========")
print("Device:", DEVICE)

for epoch in range(EPOCHS):

    # --------------------------------------
    # KL WARM-UP
    # --------------------------------------

    beta = min(
        BETA_MAX,
        BETA_MAX * (epoch + 1) / KL_WARMUP_EPOCHS
    )

    # --------------------------------------
    # TRAIN
    # --------------------------------------

    model.train()

    train_total = 0.0
    train_recon = 0.0
    train_kl = 0.0

    for voxels in train_loader:

        voxels = voxels.to(
            DEVICE,
            non_blocking=True
        )

        optimizer.zero_grad(set_to_none=True)

        reconstructed, mu, logvar, z = model(voxels)

        loss, recon_loss, kl_loss = vae_loss(
            reconstructed,
            voxels,
            mu,
            logvar,
            beta
        )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        optimizer.step()

        train_total += loss.item()
        train_recon += recon_loss.item()
        train_kl += kl_loss.item()

    train_total /= len(train_loader)
    train_recon /= len(train_loader)
    train_kl /= len(train_loader)

    # --------------------------------------
    # VALIDATION
    # --------------------------------------

    model.eval()

    val_total = 0.0
    val_recon = 0.0
    val_kl = 0.0

    with torch.no_grad():

        for voxels in val_loader:

            voxels = voxels.to(
                DEVICE,
                non_blocking=True
            )

            # Use the mean vector for deterministic validation
            mu, logvar = model.encoder(voxels)

            reconstructed = model.decoder(mu)

            loss, recon_loss, kl_loss = vae_loss(
                reconstructed,
                voxels,
                mu,
                logvar,
                BETA_MAX
            )

            val_total += loss.item()
            val_recon += recon_loss.item()
            val_kl += kl_loss.item()

    val_total /= len(val_loader)
    val_recon /= len(val_loader)
    val_kl /= len(val_loader)

    # --------------------------------------
    # SAVE BEST MODEL
    # --------------------------------------

    if val_total < best_val_loss:

        best_val_loss = val_total

        torch.save(
            {
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "train_loss": train_total,
                "val_loss": val_total,
                "val_reconstruction": val_recon,
                "val_kl": val_kl,
                "latent_dim": LATENT_DIM
            },
            CHECKPOINT_PATH
        )

        saved = " | Best model saved"

    else:
        saved = ""

    # --------------------------------------
    # LOG
    # --------------------------------------

    print(
        f"Epoch [{epoch + 1:03d}/{EPOCHS}] "
        f"Beta: {beta:.3f} | "
        f"Train: {train_total:.2f} "
        f"(Recon: {train_recon:.2f}, KL: {train_kl:.2f}) | "
        f"Val: {val_total:.2f} "
        f"(Recon: {val_recon:.2f}, KL: {val_kl:.2f})"
        f"{saved}"
    )


# ==========================================
# FINAL RESULTS
# ==========================================

print("\n========== VAE TRAINING COMPLETED ==========")

print("Best validation loss:", best_val_loss)
print("Checkpoint:", CHECKPOINT_PATH)

if torch.cuda.is_available():

    peak_memory = (
        torch.cuda.max_memory_allocated(DEVICE)
        / (1024 ** 3)
    )

    print(f"Peak GPU memory: {peak_memory:.2f} GB")
