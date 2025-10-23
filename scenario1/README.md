# Scenario 1: Image Classification

This directory contains all necessary code to reproduce the results for Scenario 1 in our study. In this attack scenario, we employ the **Cocktail Party Attack (CPA)** as the base attack, leveraging a pre-trained **VGG-16** as the shared model. The model is trained using **FedSGD** for a single local epoch with batch sizes ranging from **4 to 256**. 

The dataset used by the victim client consists of **224 x 224 images** from the **ImageNet test set**, while the surrogate dataset is a subset of the **ImageNet validation set**. To enhance the reconstruction quality, we apply denoising techniques based on:
- **Diffusion models**
- **Convolutional denoising models**

## Folder Structure

```
scenario1/
├── checkpoints/                # Pretrained model checkpoints
├── data/                       # Data folder containing noisy and ground truth images
│   ├── train_set/              # Training set of noisy images
│   ├── val_set/                # Validation set of noisy images
│   └── y/                      # Ground truth images
├── denoising_conv/             # Convolutional denoising model code
│   ├── environment.yml         # Environment file for ConvIR
│   └── main.py                 # Training script for convolutional model
├── denoising_diffusion/        # Diffusion-based denoising model code
│   ├── codes/
│   │   └── config/
│   │       └── deraining/
│   │           └── options/
│   │               └── train/
│   │                   └── refusion_guide.yml  # Configuration file for training the diffusion model
├── guide/                      # GUIDE attack code
│   ├── collect_grads.py        # Script to collect gradients
│   ├── attack.py               # Script to execute the attack
│   └── denoise.py              # Script to perform denoising during the attack
├── environment.yml             # Environment file for GUIDE
└── README.md                   # This README file
```

## Reproducing Results

### Step 1: Environment Setup

Two separate environments are required:

1. **GUIDE Environment**: Used for training the diffusion-based denoising models and executing the GUIDE attack.
2. **ConvIR Environment**: Used for training the convolutional denoising model.

To install these environments, execute:

```bash
conda env create -f environment.yml
conda env create -f denoising_conv/environment.yml
```

### Step 2: Collect Noisy Images from CPA

To obtain noisy images, launch the **Cocktail Party Attack (CPA)** multiple times using gradients computed from different images of the ImageNet training set. This process generates the dataset for training the denoising models.

> **Note**: The ImageNet dataset must be downloaded and its directory specified in `guide/datasets.py` (line 79).

To collect gradients, run:

```bash
conda activate guide
python guide/collect_grads.py --use_train_set
```

Then, execute the CPA attack to generate noisy images with different batch sizes. For example, to attack with a batch size of 8:

```bash
python3 guide/attack.py --attack=cp --batch_size=8 --nv=0.13 --l1=5 --T=7.7 --decor=5.3 --fi=1 --tv=0.1 --fi_method=direct --n_sample_fi=8 --ds=imagenet --model=vgg16 --n_log=5000 --n_log_fi=2000 --save_one_iter --reconstructed_data_path=data-folder
```

Noisy images are stored in `data-folder/x`, while their corresponding ground truth images are saved in `data-folder/y`. Gradients are collected at intervals of **2000 iterations** during the Feature Inversion phase.

By repeating this process, a diverse dataset of noisy images is created and can be split into training and validation sets for denoising model training.

### Step 3: Train the Denoising Models

#### 1. Prepare the Dataset

Organize the collected dataset into:
- `data-folder/train_set/` (Training images)
- `data-folder/val_set/` (Validation images)
- `data-folder/y/` (Ground truth images)

Modify the file `denoising_diffusion/codes/config/deraining/options/train/refusion_guide.yml` to specify the dataset paths:
- `dataroot_GT`: Path to ground truth images.
- `dataroot_LQ`: Path to noisy images.

#### 2. Train the Diffusion Model

Run the following commands:

```bash
conda activate guide
cd denoising_diffusion/codes/config/deraining/
python train.py -opt=./options/train/refusion_guide.yml
```

#### 3. Train the Convolutional Model

Execute the following command:

```bash
conda activate convir
cd denoising_conv
python3 main.py --data-dir=dataset-folder
```

where `dataset-folder` contains `train_set`, `val_set`, and `y`.

### Step 4: Download Pretrained Models

Pretrained models are available at: [Hugging Face Checkpoints](https://huggingface.co/gparrella12/guide_checkpoints/tree/main). Place them in the `checkpoints/` folder.

### Step 5: Execute the GUIDE Attack

Modify the `guide/denoise.py` file as follows:

1. **Line 46**: Specify the path to `denoising_diffusion/codes/config/deraining/options/test/cpa_conf.yml`.
   - Update `pretrain_model_G` with the diffusion model checkpoint path.
2. **Line 76**: Replace `path-to-deraining-folder` with the `denoising_diffusion/codes/config/deraining` directory path.
3. **Line 89**: Set the path to `denoising_conv`.
4. **Line 90**: Provide the convolutional model checkpoint path.

#### 1. Collect Gradients from the ImageNet Test Set

```bash
conda activate guide
python guide/collect_grads.py
```

#### 2. Execute the GUIDE Attack

For **GUIDE-P** configuration with a batch size of 256:

```bash
python guide/attack.py --attack=cp --batch_size=256 --nv=4 --l1=7 --T=3.5 --decor=7.3 --fi=1 --tv=0.1 --fi_method=direct --n_sample_fi=16 --ds=imagenet --model=vgg16 --denoise_model=blender --n_log=5000 --denoise_at_iter=24999 --n_batch=30 --exp_name=GUIDE_P
```