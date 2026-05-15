# MINT: Modality Independent Neuroimaging Transformer

## Team

Jade Warren, Manula Dombagahawatta, Noah May, Shannon Jackson, Carlos Lopez, Brendan Dang

University of California, Berkeley, Molecular Science and Software Engineering (MSSE)

## What this project is

For our 277B final, we built and compared three deep learning models for brain tumor segmentation on the BraTS 2020 dataset. The goal was to take a brain MRI scan and predict which voxels belong to the tumor and which don't.

BraTS 2020 has 369 patients, each with 4 MRI modalities (T1, T1ce, T2, FLAIR) and segmentation masks for three tumor regions:

* **ET**: Enhancing Tumor
* **TC**: Tumor Core
* **WT**: Whole Tumor

We wanted to compare not just accuracy (Dice score) but also compute cost (epoch time, memory, parameters), since Markus pointed out during office hours that a fair comparison has to take both into account. On top of the segmentation models, we also built a KV cache quantization module to study inference cost on the transformer side.

## The three models we compared

### 1. Fractal U-Net (2D)

A 2D model that operates on individual axial brain slices. Instead of using a normal double conv at every U-Net stage, we replace each block with a **FractalBlock**, which has three parallel conv paths of depth 1, 2, and 3 fused with a 1x1 conv. The idea is to capture multi scale features within a single block, without needing attention.

Architecture details:

* Encoder goes 4 channels (one per modality) to 16 to 32, with MaxPool between stages
* Bottleneck is 32 to 64
* Decoder mirrors back up with ConvTranspose2d and skip connections
* Final output is a 3 channel logit map for ET, TC, WT
* Loss is 0.5 * BCEWithLogits + 0.5 * Dice (combined loss penalizes both pixel and overlap errors)
* Adam optimizer, learning rate 1e-4, batch size 16, input shape (4, 240, 240)
* Trains on a Modal T4 GPU at around 17 minutes per epoch on the full BraTS2020 slice set

Why this approach: 2D is fast and cheap, and we wanted to see how well a non transformer approach holds up against the 3D transformer models.

### 2. U-Transformer (3D)

A full 3D model. The CNN encoder compresses the volume down to 512 channels, then a self attention block runs at the bottleneck. The decoder uses **TransformerUp** modules where encoder features become K and V and decoder features are Q. So instead of just concatenating skip connections like a normal U-Net, the decoder is actually attending to encoder context at every scale.

Architecture details:

* MONAI DiceLoss
* Adam optimizer, learning rate 1e-4, CosineAnnealingLR over 300 epochs
* Input shape (224, 224, 144) which uses around 22 GB of VRAM
* We ran this on Colab Pro with an A100

Why this approach: gives us a strong 3D transformer baseline to compare against the 2D and TransUNet results.

### 3. TransUNet3D

A 3D U-Net where you can optionally swap the bottleneck for a ViT. When `is_max_bottleneck_transformer=True`, the encoded features go through 12 layers of multi head self attention using a ViT-B/16 config before decoding. It also supports deep supervision with auxiliary outputs at each decoder stage.

We have four variants we tested:

* **CNN**: pure 3D U-Net, no transformer (sanity baseline)
* **ENCODER-ONLY**: ViT at the bottleneck, normal CNN decoder
* **DECODER-ONLY**: normal CNN encoder, Mask2Former style transformer decoder
* **FULL**: ViT bottleneck and transformer decoder together

each as a single modality and multi-modal variant to compare how much contribution each scan adds towards improving overall dice scores.
```python
from transunet3d_model import TransUNet

model = TransUNet(
    input_channels=4,
    base_num_features=32,
    num_classes=3,
    num_pool=5,
    is_max_bottleneck_transformer=True,
    patch_size=(128, 128, 128),
)
```

Why this approach: the 4 variants let us isolate which part of the transformer matters most (the encoder side, the decoder side, or both). It also lets us see how adding
additional modalities helps or hinders each model configuration.

## Bonus: KV Cache Quantization (`turboquant_pytorch/`)

This is a side project to look at inference cost on the U-Transformer. It implements **TurboQuant** (ICLR 2026), a two stage vector quantizer with near optimal distortion rate.

* **Stage 1 (MSE)**: random orthogonal rotation, then per coordinate Lloyd-Max quantization. This reduces the KV cache from FP16 down to a few bits.
* **Stage 2 (QJL)**: 1 bit Quantized Johnson-Lindenstrauss on the residuals to recover unbiased inner products.

Files:

* `lloyd_max.py`: optimal scalar quantizer (Lloyd-Max iterative algorithm)
* `turboquant.py`: core two stage quantizer
* `compressors.py`: v2 batched asymmetric attention compressor
* `compressors_v3.py`: v3 with practical improvements, this is what we actually use

The U-Transformer KV cache notebook (`U-Transformer/u_transformer_kv_cache.ipynb`) shows how much we can shrink the KV cache without tanking dice.

## Project structure

```
277B_FinalProject/
├── README.md
│
├── EDAs/                                       (data exploration before we started modeling)
│   ├── BRATs 2020 EDA.ipynb                    (original BraTS 2020 EDA)
│   ├── batch_loader.py                         (early NIfTI dataloader with IXI samples)
│   └── 3D_EDA_and_Preprocessing/
│       ├── 01_BraTS_2020_3D_EDA.ipynb
│       ├── 02_IXI_and_BraTS_3D_EDA_Comparison.ipynb
│       ├── 03_IXI_BraTS_Domain_Alignment_Feasibility_Study.ipynb
│       ├── 04_BraTS_MultiModal_Final_Prep.ipynb
│       └── BraTS_3D_EDA_&_Preprocessing_Executable.py
│
├── Fractal_U-Net/                              (2D model)
│   ├── Final_Fractal_U_Net_Model.ipynb         (full 2D pipeline: data prep, training, viz)
│   └── Fractal_U-Net_Demo/                     (runnable demo on 5 sample MRIs)
│       ├── README.md, Makefile, requirements.txt
│       ├── model.py                            (FractalUNet definition)
│       ├── run_fractal_U_net_demo.py           (`make run` entry point)
│       ├── Fract_Submission.ipynb              (notebook that produced the demo weights)
│       ├── sample_data/                        (5 .pt sample inputs)
│       └── weights/                            (trained model weights)
│
├── Trans-U-Net/                                (3D TransUNet code)
│   ├── transunet3d_model.py                    (model with all 4 variants)
│   ├── trainer.py                              (TransUNetTrainer class)
│   ├── bratsdataloader.py                      (BraTS dataset + augmentation)
│   ├── runTransUnet.ipynb                      (Colab entry point)
│   ├── TransUNet.ipynb                         (older version of the notebook)
│   ├── hungarian3d.py                          (Hungarian matcher loss)
│   ├── mask2former_transformer_decoder3d.py
│   ├── vit_model.py, vit_configs.py
│   ├── position_encoding.py
│   ├── resize_right.py, interp_methods.py      (antialiased resize)
│   ├── d2util.py, utils.py
│   ├── unet3d.py
|   |── transunet3d_debug.py
|   |──ModelOutputs                          (baseline 3D U-Net for sanity)
│   |   └── transunet3d_debug.py
|   |──testbatch_Task01_reorg                          (baseline 3D U-Net for sanity)
│       └── BRATS_472
|       └── BRATS_474
|       └── BRATS_476
│
├── U-Transformer/                              (U-Transformer model + variants)
│   ├── u_transformer.ipynb                     (model definition + single inference pass)
│   ├── u_transformer_train.ipynb               (3D training pipeline using MONAI)
│   ├── u_transformer_kv_cache.ipynb            (KV caching + torch.compile)
│   ├── u_transformer_multi_modal.ipynb
│   ├── u_transformer_multi_modal_train.ipynb
│   ├── u_transformer_multi_modal_train_kvcache.ipynb
│   └── u_transformer_multi_modal_vae.ipynb     (VAE variant)
│
├── torchio_test/                               (Modal training pipeline + torchio sandbox)
│   ├── fractal_unet/                           (Fractal U-Net Modal scripts)
│   │   ├── modal_fractal_unet_download.{ipynb,py}   (pulls data to a Modal volume)
│   │   ├── modal_fractal_unet_train.{ipynb,py}      (trains on a Modal T4 GPU)
│   │   ├── modal_fractal_unet_eval.ipynb
│   │   └── modal_fractal_unet_test.ipynb
│   ├── trans_u_net/                            (TransUNet Modal orchestration)
│   │   ├── modal_transunet_download.py         (pulls BraTS2021, around 65 GB)
│   │   └── modal_transunet_train.py            (trains any variant on a Modal A10G)
│   ├── modal_torchio_test.py                   (torchio sanity tests)
│   ├── modal_torchio_subject_test.py
│   └── tests/
│       └── torchio_test/torchio_visualization.ipynb   (IXI viz + augmentation demo)
│
├── turboquant_pytorch/                         (KV cache quantization module)
│   ├── lloyd_max.py                            (Lloyd-Max scalar quantizer)
│   ├── turboquant.py                           (two stage quantizer, MSE + QJL)
│   ├── compressors.py                          (v2 batched compressor)
│   └── compressors_v3.py                       (v3, what we use)
│
├── sample_imgs/                                (4 IXI .nii files for viz tests)
├── UNet3d.ipynb                                (baseline 3D U-Net)
├── ViT.ipynb                                   (standalone ViT exploration)
└── (shared at root)
    ├── utils.py                                (LayerScale, Upsample, activations)
    ├── vit_configs.py                          (ViT-B/16 config)
    └── vit_model.py                            (ViT components)
```

## Dataset

* **BraTS 2020**: 369 patients, 4 MRI modalities, 3 tumor region masks
* For the **Fractal U-Net** we used the pre sliced HDF5 version from Kaggle (`awsaf49/brats2020-training-data`). Each `.h5` is one axial slice with image shape `(H, W, 4)` (4 modalities) and mask shape `(H, W, 3)` (one binary mask per tumor region). This saved us from having to redo the slicing ourselves.
* For **TransUNet3D and U-Transformer** we used the original NIfTI volumes (BraTS 2021 from `dschettler8845/brats-2021-task1`) since those models need full 3D volumes.
* `sample_imgs/` has 4 IXI T1 scans we use as a sanity check to confirm our loading and augmentation pipelines are working.

## Setup

```bash
git clone <repo-url>
cd 277B_FinalProject

python -m venv .venv && source .venv/bin/activate

# core deps for the notebooks
pip install torch numpy h5py nibabel torchio matplotlib scipy ml-collections fvcore

# Modal based training pipeline
pip install modal kagglehub
modal token new
modal secret create kaggle-auth KAGGLE_API_TOKEN=<your-kaggle-token>
```

For the Fractal U-Net demo (no Modal needed, just runs on a few sample MRIs locally):

```bash
cd Fractal_U-Net/Fractal_U-Net_Demo
make setup   # creates venv + installs deps
make run     # runs inference on the 5 samples + opens output PNGs
```

## How to run

### Step 1: Fractal U-Net on Modal (T4 GPU)

```bash
cd torchio_test/fractal_unet

# 1a. Download BraTS2020 sliced data to a Modal volume (around 5 min, one time)
modal run modal_fractal_unet_download.py

# 1b. Smoke test first to verify the pipeline runs end to end
modal run modal_fractal_unet_train.py::main --smoke 50 --epochs 1

# 1c. Full training (use --detach so network hiccups do not kill the run)
modal run --detach modal_fractal_unet_train.py::main --smoke 0 --epochs 20

# 1d. Evaluation in the notebook
jupyter notebook modal_fractal_unet_eval.ipynb
```

Each training run writes to the `fractal-ckpts` Modal volume:

* `fractal_unet_best.pt`: best checkpoint (by mean val dice)
* `training_history.json`: per epoch losses and per region dice
* `training_curves.png`: auto generated training curves

Pull them down locally with:

```bash
modal volume get fractal-ckpts <filename>
```

### Step 2: TransUNet3D

Download the makefile and requirements.txt into a folder locally

Open a terminal in the same folder as the make file and requirements.txt

```bash
#downloads all required packages and pretrained models
make setup

#run pretrained models using specified model and MM- MultiModal or SM- Singe Modality
(there are a total of 20 models but we only provided a few for demonstration purposes)

#runs FullTransUnet Multimodality using T1, T1ce, T2 and FLAIR
make run MODEL=FullTransUNet INPUT=MM

or
#runs CNN using Single Modality with scantype T1ce
make run MODEL=CNN INPUT=SM MODALITY=t1ce

or
#runs DECODER-ONLY Multimodality using T1, T1ce, T2 and FLAIR
make run MODEL=DECODER-ONLY INPUT=MM

#deletes temp envirnoment and downloaded temp repo
make clean
```

### Step 3: U-Transformer

The U-Transformer notebooks run end to end in Colab Pro (A100 required since the inputs are full 3D volumes):

```bash
jupyter notebook U-Transformer/u-transformer-multi-modal-train.ipynb
```

For the KV cache experiment:

```bash
jupyter notebook U-Transformer/u_transformer_kv_cache.ipynb
```

Local inference:
```bash
cd U-transformer
pip install -r requirement.txt
python inference.py
```
This should produce a mosaic cross-section of the VAE-UT output.  U-Transformer/seg_mosaic.png contains an example visualization of a segmentation.
Example segmentations of a full image can be found in these files: /U-Transformer/monai_data/BRATS_277_example1.nii.gz (image) and /U-Transformer/monai_data/BRATS_277_example1_seg.nii.gz (segmentation). These can be viewed at the nifti viewer found here: https://socr.umich.edu/HTML5/BrainViewer/

## Augmentation

Markus emphasized that augmentation was required for the project. We used **TorchIO** because it understands medical imaging conventions (for example `axes=('LR',)` flips the anatomical left right regardless of the NIfTI orientation, so we don't have to manually figure out which axis is which).

Our augmentation pipeline:

* **Spatial** (applied to image AND mask, since they have to stay aligned):
  * RandomFlip on all spatial axes
  * RandomAffine with around 10 degree rotation and 10 percent scale
* **Intensity** (image ONLY, because corrupting a label map is bad):
  * RandomNoise with std 0.05
  * RandomBiasField (this simulates the MRI bias field artifact)
  * RandomGamma for brightness variation
  * RescaleIntensity at the end to normalize back to [0, 1]

The visualization notebook at `torchio_test/tests/torchio_test/torchio_visualization.ipynb` runs our pipeline on real IXI scans and shows before vs after so we can sanity check that the augmentation is working as expected.

## How we compared across models

Markus also flagged a few things that could bias a head to head comparison, which we had to address:

1. **Different loss functions**: each model originally used a different training loss (BCE+Dice for the fractal model, Hungarian matching for the TransUNet ED variants). For the final comparison we evaluate everyone on the same Dice metric so no one gets a built in advantage.
2. **2D vs 3D Dice**: the fractal model produces per slice predictions, while the 3D models produce per volume. Per slice dice gets inflated by background only slices that score a trivial 1.0. To make the comparison fair, we reassemble the fractal predictions back into 3D volumes before scoring so all three models report **volume level Dice**.
3. **BraTS region reporting**: instead of binary tumor vs no tumor, we report Dice separately for ET, TC, and WT. This matches how the BraTS challenge officially reports results and lets us see which model is good at which sub task.

## Status

All three models trained end to end and evaluated under the unified per region Dice protocol described above. Compute cost (epoch time, memory, parameter count) tracked for all of them. KV cache quantization integrated into the U-Transformer inference path. The final comparison numbers and qualitative visualizations (input, ground truth, predicted mask side by side) are in the respective evaluation notebooks.
