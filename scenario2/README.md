# Scenario 2: Face Recognition Attack with ROG

This folder contains all the necessary code to reproduce the results of **Scenario 2** as presented in our paper. In this attack scenario, we consider **ROG** as the base attack, utilizing **ResNet-18** as the shared model, trained for a face recognition task. The victim client’s data consists of **128 × 128** images from a subset of identities in **VGGFace2**, while the surrogate dataset comprises distinct and non-overlapping identities from the same dataset.

## Folder Organization
```
scenario2/
├── denoising_diffusion/  # Code for training diffusion-based denoising models
│   ├── codes/
│   │   ├── config/
│   │   │   └── sisr/
│   │   │       └── options/
│   │   │           └── train/
│   │   │               ├── denoising.yml  # Training config for denoising model
│   │   │               ├── denoising_qsgd.yml  # Training config with QSGD defense
│   │   │               └── denoising_topk.yml  # Training config with TOP-K defense
│   │   └── train.py  # Script to train the denoising model
├── rog/  # Code for executing the ROG attack
│   ├── model_zoos/  # Storage for required attack models
│   ├── rogutils/
│   │   ├── config_rog_guide_vggface2.yaml  # ROG attack without defenses
│   │   ├── config_rog_guide_vggface2_qsgd.yaml  # ROG attack with QSGD defense
│   │   ├── config_rog_guide_vggface2_topk.yaml  # ROG attack with TOP-K defense
│   │   ├── config_rog_guide_vggface2_test.yaml  # Testing ROG attack without defenses
│   │   ├── config_rog_guide_vggface2_test_qsgd.yaml  # Testing ROG attack with QSGD defense
│   │   └── config_rog_guide_vggface2_test_topk.yaml  # Testing ROG attack with TOP-K defense
│   ├── src/
│   │   └── denoise.py  # Script to apply denoising during the attack
├── checkpoints/  # Storage for pretrained models
├── environment.yml  # Environment configuration file for ROG
├── attack_fedavg.py  # Main script to execute the ROG attack
```

## Steps to Reproduce the Results

### Step 1: Environment Setup
Two separate environments are required to execute the provided code:

1. **GUIDE Environment**: Used for training diffusion-based denoising models. This environment is already defined in **Scenario 1** (`scenario1/environment.yml`).
2. **ROG Environment**: Required to execute the ROG attack.

To install these environments, run the following commands:
```bash
conda env create -f scenario1/environment.yml  # If not already executed
conda env create -f environment.yml
```

### Step 2: Collecting Noisy Images from ROG
To collect noisy images, launch the ROG attack multiple times using gradients calculated from different images in the **VGGFace2** dataset. This will generate a dataset for denoising.

> **Note:**
> - The VGGFace2 dataset must be downloaded and available in the directory specified in `src/dataloader.py` (line 63).
> - Download the required subset from [this link](https://drive.google.com/file/d/1K56kVYHHDfLA2Anm7ga0tQolMwIPk6R8/view).
> - Download necessary model files from [Hugging Face](https://huggingface.co/erickyue/rog_modelzoo/tree/main) and place them in `scenario2/rog/model_zoos`.

To execute the ROG attack and collect noisy images, use the following commands:
```bash
conda activate rog
python attack_fedavg.py --config=./rogutils/config_rog_guide_vggface2.yaml  # Without defenses
python attack_fedavg.py --config=./rogutils/config_rog_guide_vggface2_qsgd.yaml  # With QSGD defense
python attack_fedavg.py --config=./rogutils/config_rog_guide_vggface2_topk.yaml  # With TOP-K defense
```
> **Ensure** that the `dataset_path` option in the YAML configuration files is set to the correct data directory.

### Step 3: Training the Denoising Models
#### Data Organization
Ensure the dataset is structured as follows:
```
data-folder/
├── train_set/
│   ├── gt/  # Ground truth images
│   ├── lr/  # Noisy images
├── val_set/
│   ├── gt/  # Ground truth validation images
│   ├── lr/  # Noisy validation images
```

Modify the following file to set the dataset paths:
```
scenario2/denoising_diffusion/codes/config/sisr/options/train/denoising.yml
```
- `dataroot_GT`: Path to ground truth images.
- `dataroot_LQ`: Path to noisy images.

#### Training the Diffusion Model
Run the following commands:
```bash
conda activate guide
cd scenario2/denoising_diffusion/codes/config/sisr
python train.py -opt=./options/train/denoising.yml  # Standard denoising model
python train.py -opt=./options/train/denoising_qsgd.yml  # For QSGD defense
python train.py -opt=./options/train/denoising_topk.yml  # For TOP-K defense
```

#### Pretrained Models
Pretrained models are available at: [Hugging Face Checkpoints](https://huggingface.co/gparrella12/guide_checkpoints/tree/main). Place them in the `checkpoints/` folder.

### Step 4: Executing GUIDE Attack
Once the trained denoising models are in `checkpoints/`, modify the following file:
```
scenario2/rog/src/denoise.py (Line 53)
```
Set the correct path to `scenario2/denoising_diffusion/codes/config/sisr/test_rog.py`.

Modify the selected configuration file (e.g., `scenario2/rog/rogutils/config_rog_guide_vggface2_test.yaml`):
- `diffusion_config_file`: Path to the diffusion model configuration. All configuration for test the diffusion models are in the `scenario2/denoising_diffusion/codes/config/sisr/options/test` folder.
- Within the `diffusion_config_file` selected, set `pretrain_model_G` to the trained model checkpoint.
- `dataset_path_check`: Path to the training dataset (for validation purposes).

Run the attack using:
```bash
python attack_fedavg.py --config=./rogutils/config_rog_guide_vggface2_test.yaml
```
To test different defenses, use:
```bash
python attack_fedavg.py --config=./rogutils/config_rog_guide_vggface2_test_qsgd.yaml  # QSGD defense
python attack_fedavg.py --config=./rogutils/config_rog_guide_vggface2_test_topk.yaml  # TOP-K defense
```

---
By following these steps, you can successfully reproduce the experimental results of **Scenario 2**. Ensure that all configurations and dataset paths are correctly set before running the experiments.

