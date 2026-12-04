# FantasyForge 🐉
### AI-Powered 3D Fantasy Creature Generation

FantasyForge is a generative AI project that uses a **3D Convolutional Variational Autoencoder (VAE)** to learn the geometric patterns of fantasy creatures and generate new creature variations.

The project converts 3D creature models into voxel representations, trains a deep learning model to learn their shapes, and reconstructs generated voxel grids into 3D meshes. The generated creatures can then be loaded into the Godot game engine.

## 🎯 Project Objectives

- Build a dataset of 3D fantasy creature models.
- Convert 3D meshes into voxel representations.
- Train a 3D Convolutional VAE to learn creature geometry.
- Generate creature variations through latent-space manipulation.
- Convert generated voxel grids into 3D meshes.
- Integrate the generation pipeline with Godot using a FastAPI backend.

## 🧠 How It Works

The FantasyForge pipeline consists of the following stages:

1. **Dataset Preparation:** Collect 3D fantasy creature models in PLY format.
2. **Voxelization:** Convert each 3D model into a binary 32 × 32 × 32 voxel grid.
3. **Data Augmentation:** Apply rotations, mirroring, translations, and scaling to improve training diversity.
4. **Model Training:** Train a 3D Convolutional Variational Autoencoder.
5. **Latent-Space Manipulation:** Encode an existing creature and introduce controlled Gaussian noise into its latent representation.
6. **Mesh Reconstruction:** Convert the generated voxel grid into an OBJ mesh.
7. **Godot Integration:** Send generation requests through FastAPI and display generated creatures in Godot.

## 🏗️ Model Architecture

FantasyForge uses a 3D Convolutional Variational Autoencoder.

The architecture consists of:

- **Encoder:** Learns spatial features from 3D voxel grids.
- **Latent Space:** Represents learned creature features using 256 dimensions.
- **Decoder:** Reconstructs voxel grids from latent representations.

The VAE is trained using a combination of reconstruction loss and KL divergence.

**Loss function:**

`Total Loss = Reconstruction Loss + β × KL Divergence`

For creature variation, the project uses latent-space perturbation:

`z = μ + αε`

Where:
- `μ` = Latent mean of the selected creature.
- `α` = Noise strength.
- `ε` = Random Gaussian noise.

This currently focuses on generating variations around existing creatures rather than reliable unconditional generation from random latent vectors.

## 📊 Dataset

| Property | Details |
|---|---|
| Original 3D models | 362 |
| Training samples | 325 |
| Validation samples | 37 |
| Input format | PLY |
| Representation | Binary voxel grid |
| Voxel resolution | 32 × 32 × 32 |
| Data augmentation | Enabled for training |

All 362 creature models were successfully converted into voxel representations.

## ⚙️ Training Configuration

| Parameter | Value |
|---|---|
| Model | 3D Convolutional VAE |
| Latent dimension | 256 |
| Model parameters | Approximately 7.6 million |
| Epochs | 100 |
| Batch size | 4 |
| Optimizer | Adam |
| Learning rate | 0.0001 |
| Training device | NVIDIA GPU |
| KL weight | Gradually increased to 1.0 |

## 📈 Experimental Results

The model completed 100 training epochs.

| Metric | Result |
|---|---:|
| Best validation loss | 2372.05 |
| Best epoch | 98 |
| Final epoch validation loss | 2433.90 |
| Training samples | 325 |
| Validation samples | 37 |

The best checkpoint was saved at epoch 98.

*Note: Loss values represent the combined reconstruction and KL divergence objective. They are not accuracy percentages.*

## 🧪 Experiments and Challenges

During development, multiple approaches and datasets were explored.

### 1. Dataset Exploration – Objaverse and Meshy AI

Initially experimented with **Objaverse** to collect 3D assets. However, keyword-based extraction returned many unrelated objects, making it difficult to build a focused fantasy creature dataset.

To address this, switched to the **MESHY.AI 3D Creatures Labelled Dataset**, which provided a more relevant collection of fantasy creature models.

**Decision:** Used the Meshy AI dataset as the primary dataset for FantasyForge, consisting of 362 3D creature models in PLY format.

### 2. Point Cloud Reconstruction

Initially experimented with PointNet and point-cloud representations. Although the model reconstructed point positions, converting the results into clean connected meshes produced irregular shapes and faces.

**Decision:** Explored voxel-based representation for more structured geometry generation.

### 3. Voxel-Based Generation

The voxel approach provided a structured representation of 3D geometry. However, the 32³ resolution limits small details, and the reconstructed meshes can appear blocky.

### 4. Latent-Space Generation

Unconditional random latent sampling did not consistently produce meaningful creatures.

**Decision:** Used controlled noise around an existing creature's latent representation to generate more recognizable variations.

## 🔌 Godot Integration

FantasyForge connects its Python-based AI generation system to Godot through a FastAPI backend.

**Workflow:**

`Godot → FastAPI → PyTorch VAE → Generated Voxels → OBJ Mesh → Godot`

The backend provides:

- `POST /generate` — Generates a creature variation.
- `GET /generated/{creature_id}.obj` — Serves the generated OBJ mesh.

Godot uses HTTP requests to communicate with the backend, loads the generated OBJ geometry, builds an ArrayMesh, and displays the creature in the scene.

## 📥 Dataset & Model Downloads

The complete dataset and pretrained model are hosted externally to keep this GitHub repository lightweight.

### Dataset

The project uses 362 3D fantasy creature models in PLY format.

- **Original dataset:** [MESHY.AI 3D Creatures Dataset](https://huggingface.co/datasets/tfnn/MESHY.AI_363_PLY_Creatures_Labelled/tree/main)

### Pretrained Model

- **Checkpoint:** [FantasyForge Voxel VAE Checkpoint](https://huggingface.co/datasets/surajpatil06/Voxel_VAE_checkpoint/tree/main)
- **File:** `best_voxel_vae.pth`

### Important

The pretrained checkpoint and sample voxel files are required to run the generation demo without training.

The complete original dataset is only required if you want to reproduce the training process or train the model again.

**Note:** The checkpoint alone is not sufficient for the current generation pipeline if the server also needs existing voxel samples as inputs. Make sure to download and place the required sample voxel files in the expected dataset directory before starting the API.

## 🛠️ Technologies Used

- Python
- PyTorch
- NumPy
- Open3D
- FastAPI
- Uvicorn
- Godot Engine
- 3D Convolutional Neural Networks
- Variational Autoencoders
- Voxel-based 3D Representation

## 🚀 Running the Project

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/FantasyForge.git
cd FantasyForge
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

Install a compatible PyTorch build for your system and GPU using the official [PyTorch installation instructions](https://pytorch.org/get-started/locally/).

### 4. Download the pretrained checkpoint and sample voxels

Download `best_voxel_vae.pth` from the [checkpoint repository](https://huggingface.co/datasets/surajpatil06/Voxel_VAE_checkpoint/tree/main).

Place it in:

```text
outputs/checkpoints/best_voxel_vae.pth
```

Download the required sample voxel files and place them in the directory expected by the generation server.

If you want to train the model from scratch instead, download the original PLY dataset and continue with the next steps.

### 5. Prepare the dataset (training from scratch)

Place the original PLY creature models in:

```text
dataset/raw/
```

Run the voxelization script:

```bash
python src/voxelize.py
```

### 6. Train the VAE (training from scratch)

```bash
python src/train_voxel_vae.py
```

The trained checkpoint should be available at:

```text
outputs/checkpoints/best_voxel_vae.pth
```

### 7. Start the generation API

```bash
python -m uvicorn src.server:app --host 0.0.0.0 --port 8000
```

### 8. Run the Godot project

Open the Godot project and run the main scene while the FastAPI server is running.

Use the configured generation input to request and display new creatures.

## 🔮 Future Improvements

- Increase voxel resolution for better geometric detail.
- Improve mesh reconstruction using Marching Cubes and smoothing.
- Improve unconditional latent-space generation.
- Expand and improve the creature dataset.
- Generate more diverse creature shapes.
- Add user-controlled creature customization.

## 👨‍💻 Project Status

**Working prototype**

The project demonstrates a complete experimental pipeline from 3D creature data preparation and VAE training to mesh reconstruction and Godot integration.

The current implementation generates recognizable variations from existing creature representations, with further work needed for more reliable unconditional generation and higher-quality meshes.

---

**FantasyForge — Exploring Generative AI for 3D Creature Creation.**
