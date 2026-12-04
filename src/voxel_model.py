
import torch
import torch.nn as nn


# ==========================================
# 3D CNN ENCODER
# ==========================================

class VoxelEncoder(nn.Module):

    def __init__(self, latent_dim=256):

        super().__init__()

        self.encoder = nn.Sequential(

            # 32 -> 16
            nn.Conv3d(1, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True),

            # 16 -> 8
            nn.Conv3d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),

            # 8 -> 4
            nn.Conv3d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm3d(128),
            nn.ReLU(inplace=True),

            nn.Flatten()
        )

        self.fc = nn.Linear(128 * 4 * 4 * 4, latent_dim)

    def forward(self, x):

        x = self.encoder(x)

        return self.fc(x)


# ==========================================
# 3D CNN DECODER
# ==========================================

class VoxelDecoder(nn.Module):

    def __init__(self, latent_dim=256):

        super().__init__()

        self.fc = nn.Linear(
            latent_dim,
            128 * 4 * 4 * 4
        )

        self.decoder = nn.Sequential(

            nn.ConvTranspose3d(
                128, 64,
                kernel_size=4,
                stride=2,
                padding=1
            ),

            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),

            nn.ConvTranspose3d(
                64, 32,
                kernel_size=4,
                stride=2,
                padding=1
            ),

            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True),

            nn.ConvTranspose3d(
                32, 1,
                kernel_size=4,
                stride=2,
                padding=1
            ),

            nn.Sigmoid()
        )

    def forward(self, z):

        x = self.fc(z)

        x = x.view(-1, 128, 4, 4, 4)

        return self.decoder(x)


# ==========================================
# COMPLETE AUTOENCODER
# ==========================================

class VoxelAutoencoder(nn.Module):

    def __init__(self, latent_dim=256):

        super().__init__()

        self.encoder = VoxelEncoder(latent_dim)
        self.decoder = VoxelDecoder(latent_dim)

    def forward(self, x):

        z = self.encoder(x)

        reconstructed = self.decoder(z)

        return reconstructed, z


# ==========================================
# MODEL TEST
# ==========================================

if __name__ == "__main__":

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = VoxelAutoencoder(latent_dim=256).to(device)

    dummy_input = torch.randn(
        2, 1, 32, 32, 32
    ).to(device)

    reconstructed, latent = model(dummy_input)

    parameters = sum(
        p.numel() for p in model.parameters()
    )

    print("Device:", device)

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    print("\n========== VOXEL MODEL TEST ==========")
    print("Input shape:", dummy_input.shape)
    print("Latent shape:", latent.shape)
    print("Reconstructed shape:", reconstructed.shape)
    print("Total parameters:", parameters)
