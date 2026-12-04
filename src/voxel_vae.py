
import torch
import torch.nn as nn


# ==========================================
# VAE ENCODER
# ==========================================

class VoxelVAEEncoder(nn.Module):

    def __init__(self, latent_dim=256):

        super().__init__()

        self.features = nn.Sequential(

            # 32 -> 16
            nn.Conv3d(1, 32, 4, 2, 1),
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True),

            # 16 -> 8
            nn.Conv3d(32, 64, 4, 2, 1),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),

            # 8 -> 4
            nn.Conv3d(64, 128, 4, 2, 1),
            nn.BatchNorm3d(128),
            nn.ReLU(inplace=True),

            nn.Flatten()
        )

        self.fc_mu = nn.Linear(
            128 * 4 * 4 * 4,
            latent_dim
        )

        self.fc_logvar = nn.Linear(
            128 * 4 * 4 * 4,
            latent_dim
        )

    def forward(self, x):

        features = self.features(x)

        mu = self.fc_mu(features)

        logvar = self.fc_logvar(features)

        return mu, logvar


# ==========================================
# REPARAMETERIZATION
# ==========================================

def reparameterize(mu, logvar):

    std = torch.exp(0.5 * logvar)

    epsilon = torch.randn_like(std)

    z = mu + std * epsilon

    return z


# ==========================================
# VAE DECODER
# ==========================================

class VoxelVAEDecoder(nn.Module):

    def __init__(self, latent_dim=256):

        super().__init__()

        self.fc = nn.Linear(
            latent_dim,
            128 * 4 * 4 * 4
        )

        self.decoder = nn.Sequential(

            # 4 -> 8
            nn.ConvTranspose3d(
                128, 64, 4, 2, 1
            ),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),

            # 8 -> 16
            nn.ConvTranspose3d(
                64, 32, 4, 2, 1
            ),
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True),

            # 16 -> 32
            nn.ConvTranspose3d(
                32, 1, 4, 2, 1
            ),

            nn.Sigmoid()
        )

    def forward(self, z):

        x = self.fc(z)

        x = x.view(
            -1, 128, 4, 4, 4
        )

        return self.decoder(x)


# ==========================================
# COMPLETE VOXEL VAE
# ==========================================

class VoxelVAE(nn.Module):

    def __init__(self, latent_dim=256):

        super().__init__()

        self.encoder = VoxelVAEEncoder(latent_dim)

        self.decoder = VoxelVAEDecoder(latent_dim)

    def forward(self, x):

        mu, logvar = self.encoder(x)

        z = reparameterize(mu, logvar)

        reconstructed = self.decoder(z)

        return reconstructed, mu, logvar, z


# ==========================================
# MODEL TEST
# ==========================================

if __name__ == "__main__":

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = VoxelVAE(
        latent_dim=256
    ).to(device)

    dummy_input = torch.randn(
        2, 1, 32, 32, 32
    ).to(device)

    reconstructed, mu, logvar, z = model(
        dummy_input
    )

    parameters = sum(
        p.numel() for p in model.parameters()
    )

    print("Device:", device)

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    print("\n========== VOXEL VAE TEST ==========")

    print("Input shape:", dummy_input.shape)
    print("Mean shape:", mu.shape)
    print("Log variance shape:", logvar.shape)
    print("Sampled latent shape:", z.shape)
    print("Reconstructed shape:", reconstructed.shape)

    print("Total parameters:", parameters)
