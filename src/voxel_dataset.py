
import numpy as np
import torch
from torch.utils.data import Dataset
from pathlib import Path
import random


class VoxelDataset(Dataset):

    def __init__(
        self,
        voxel_directory,
        augment=True
    ):

        self.voxel_directory = Path(voxel_directory)

        self.files = sorted(
            self.voxel_directory.glob("*.npy")
        )

        self.augment = augment

        print("Voxel dataset loaded:", len(self.files))
        print("Augmentation:", self.augment)

    def __len__(self):
        return len(self.files)

    def rotate_z(self, voxels):

        rotations = random.choice([0, 1, 2, 3])

        # Rotate around the Z axis
        return np.rot90(
            voxels,
            k=rotations,
            axes=(0, 1)
        ).copy()

    def mirror_x(self, voxels):

        if random.random() < 0.5:
            voxels = np.flip(voxels, axis=0).copy()

        return voxels

    def translate(self, voxels, max_shift=2):

        shift = [
            random.randint(-max_shift, max_shift)
            for _ in range(3)
        ]

        translated = np.roll(
            voxels,
            shift=shift,
            axis=(0, 1, 2)
        )

        # Remove voxels that wrapped around the boundaries
        for axis, amount in enumerate(shift):

            if amount > 0:
                index = [slice(None)] * 3
                index[axis] = slice(0, amount)
                translated[tuple(index)] = 0

            elif amount < 0:
                index = [slice(None)] * 3
                index[axis] = slice(amount, None)
                translated[tuple(index)] = 0

        return translated.copy()

    def scale(self, voxels):

        factor = random.uniform(0.9, 1.1)

        occupied = np.argwhere(voxels > 0)

        if len(occupied) == 0:
            return voxels

        center = (np.array(voxels.shape) - 1) / 2

        scaled = np.zeros_like(voxels)

        new_positions = np.round(
            (occupied - center) * factor + center
        ).astype(int)

        valid = np.all(
            (new_positions >= 0) &
            (new_positions < np.array(voxels.shape)),
            axis=1
        )

        new_positions = new_positions[valid]

        scaled[
            new_positions[:, 0],
            new_positions[:, 1],
            new_positions[:, 2]
        ] = 1

        return scaled

    def augment_voxel(self, voxels):

        voxels = self.rotate_z(voxels)
        voxels = self.mirror_x(voxels)
        voxels = self.translate(voxels)
        voxels = self.scale(voxels)

        return voxels

    def __getitem__(self, index):

        file_path = self.files[index]

        voxels = np.load(file_path).astype(np.float32)

        if self.augment:
            voxels = self.augment_voxel(voxels)

        return torch.from_numpy(
            voxels.copy()
        ).unsqueeze(0)


if __name__ == "__main__":

    ROOT = Path(__file__).resolve().parent.parent

    dataset = VoxelDataset(
        ROOT / "dataset" / "voxels",
        augment=True
    )

    original = np.load(dataset.files[0])

    sample1 = dataset[0]
    sample2 = dataset[0]

    print("\n========== AUGMENTATION TEST ==========")
    print("Original shape:", original.shape)
    print("Tensor shape:", sample1.shape)
    print("Tensor dtype:", sample1.dtype)
    print("Original occupied:", original.sum())
    print("Augmented occupied:", sample1.sum())

    print(
        "Two augmented samples equal:",
        torch.equal(sample1, sample2)
    )
