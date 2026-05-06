More info for our Modality Independent Novel Neuroimaging Transformer (MINNT) 277B Final Project to come....

## Overview

This project explores transformer-based architectures for brain tumor segmentation using BraTS 2020. We implement and compare three models: a 2D Fractal U-Net, a 3D U-Transformer, and a TransUNet3D. The dataset has 369 patient scans with four MRI modalities (T1, T1ce, T2, FLAIR) and labels for three tumor regions: whole tumor (WT), tumor core (TC), and enhancing tumor (ET). We also built a custom KV cache quantization module to look at inference cost.

## Project Structure

```
277B_FinalProject/
  Fractal U-Net/
  Final_Fractal_U_Net_Model.ipynb 2D pipeline: EDA, FractalUNet, training
  Fractal_U-Net_Demo/             Deliverable for running the FractalUNet Model on a set of sample images
  
      __pycache__/                     Python cache files
      sample_data/                     Sample MRI inputs (.pt files)
      weights/                         Trained model weights

      Fract_Submission.ipynb           Notebook which created the weights for this demo
      Makefile                         Automation for setup/run/reset
      README.md                        Instructions for running the demo
      model.py                         Fractal U-Net model definition
      requirements.txt                 Python dependencies
      run_fractal_U_net_demo.py        Script to run inference on sample data

  u_transformer_train.ipynb      3D training pipeline with MONAI
  u_transformer.ipynb            U-Transformer model definition and single inference pass
  u_transformer_kv_cache.ipynb   Same model with KV caching and torch.compile
  EDA_BraTS2020.ipynb            Standalone EDA before we started building models
  transunet3d_model.py           TransUNet3D: 3D U-Net with optional ViT bottleneck
  vit_model.py                   ViT components used by TransUNet3D
  vit_configs.py                 ViT-B/16 config (768 hidden, 12 heads, 12 layers)
  utils.py                       Shared utilities: LayerScale, Upsample, activations
  batch_loader.py                Custom DataLoader for NIfTI files (early dev, IXI samples)
  turboquant_pytorch/            KV cache quantization module
    lloyd_max.py                 Lloyd-Max optimal scalar quantizer
    turboquant.py                Core two-stage quantizer (MSE + QJL)
    compressors.py               V2: batched asymmetric attention compressor
    compressors_v3.py            V3: practical improvements, what we actually use
```
## Architectures

### Fractal U-Net

This works on 2D slices. We replace every standard conv block in a U-Net with a FractalBlock, which runs three parallel conv paths at depths 1, 2, and 3 and merges them with a 1x1 conv. The idea is to capture features at different scales without needing attention. The encoder goes 4ch to 16 to 32 with MaxPool, bottleneck is 32 to 64, decoder mirrors back up with ConvTranspose2d and skip connections, output is a 1 channel binary mask. We use BCEWithLogitsLoss, Adam at lr=1e-3, batch size 8, and 240x240x4 inputs.

### U-Transformer

This works on full 3D volumes. The CNN encoder compresses down to 512 channels, then a self-attention block runs at the bottleneck. The decoder uses TransformerUp modules where encoder features become keys and values and decoder features are the queries, so instead of just concatenating skip connections the decoder is actually attending to encoder context at each scale. We use MONAI DiceLoss, Adam at lr=1e-4, CosineAnnealingLR over 300 epochs, and 224x224x144 inputs. This needs about 22GB VRAM so we ran it on Colab Pro with an A100.

### TransUNet3D

A 3D U-Net where you can optionally swap the bottleneck for a ViT. When is_max_bottleneck_transformer is True, encoded features go through 12 layers of multi-head self-attention using ViT-B/16 config before decoding. Also supports deep supervision with auxiliary outputs at each decoder stage. The encoder and decoder depth and width are fully configurable through num_pool and base_num_features.

```python
from transunet3d_model import TransUNet

model = TransUNet(
    input_channels=4,
    base_num_features=32,
    num_classes=3,
    num_pool=5,
    is_max_bottleneck_transformer=True,
    patch_size=(128, 128, 128)
)
```
## KV Cache Quantization (turboquant_pytorch)
