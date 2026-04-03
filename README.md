# MINNT: Modality Independent Novel Neuroimaging Transformer

277B Final Project

## Overview

This project explores different transformer based architectures for brain tumor segmentation using the BraTS 2020 dataset. The main idea is to take a standard U-Net and integrate attention mechanisms to see if we can improve segmentation performance across MRI modalities (T1, T1c, T2, FLAIR). We implement and compare three models: a U-Transformer, a Fractal U-Net, and a TransUNet3D.

## Architectures

### U-Transformer (u_transformer.ipynb)

This is a 3D U-Net with multi-head self-attention and cross-attention built in. The encoder downsamples through four stages (64, 128, 256, 512 channels) and the bottleneck applies self-attention at the lowest spatial resolution. The decoder uses TransformerUp modules that apply cross-attention between encoder and decoder features instead of just concatenating skip connections. We use MONAI for the data pipeline and train with mixed precision on 224 x 224 x 144 volumes.

### Fractal U-Net (Fractal U-Net (1).ipynb)

This one works on 2D slices instead of full 3D volumes. The key difference from a regular U-Net is that we replace the standard convolution blocks with FractalBlocks. Each FractalBlock has three parallel paths with 1, 2, and 3 convolutions respectively, and their outputs get concatenated. The idea is to capture features at different levels of complexity without needing attention. We train on 240 x 240 slices with all 4 MRI channels as input using BCE loss and Adam. The notebook also includes a baseline U-Net so we can directly compare the two.

### TransUNet3D (transunet3d_model.py)

This is a full 3D U-Net where we can optionally swap the bottleneck for a Vision Transformer. The encoder uses configurable conv blocks with batch norm and leaky ReLU, and when the transformer bottleneck is enabled, the ViT processes the encoded features using patch embeddings and 12 layers of multi-head self-attention (ViT-B/16 config with 768 hidden dim and 12 heads). It also supports deep supervision for multi-scale learning. The ViT components live in vit_model.py, the config is in vit_configs.py, and shared utilities like LayerScale and upsampling are in utils.py.

## Project Structure

```
277B_FinalProject/
  README.md
  u_transformer.ipynb           U-Transformer training notebook (3D, MONAI)
  Fractal U-Net (1).ipynb       Fractal U-Net training notebook (2D slices)
  transunet3d_model.py          TransUNet3D model definition
  vit_model.py                  Vision Transformer components for 3D
  vit_configs.py                ViT-B/16 configuration
  utils.py                      Shared utilities (LayerScale, Upsample, activations)
```

## Dataset

We use the BraTS 2020 (Brain Tumor Segmentation Challenge) dataset. Each patient has 4 MRI modalities: T1, T1ce, T2, and FLAIR. The segmentation labels cover three tumor regions: whole tumor, tumor core, and enhancing tumor. For the 3D models we load data through MONAI's DecathlonDataset as Nifti volumes, and for the 2D Fractal U-Net we pull slices from Kagglehub in H5 format.

## Dependencies

Python 3.8+, PyTorch, MONAI, NumPy, SciPy, ml_collections, matplotlib, h5py, kagglehub, scikit-learn, tqdm

## How to Run

For the U-Transformer and Fractal U-Net, just open the notebook and run all cells. MONAI will handle downloading the BraTS data automatically. The Fractal U-Net notebook uses kagglehub so you will need a Kaggle account set up for that.

For TransUNet3D you can import and instantiate the model like this:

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
