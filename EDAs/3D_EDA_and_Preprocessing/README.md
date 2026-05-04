# 3D Medical Image Segmentation Preprocessing
This folder contains a standardized preprocessing pipeline for 3D multi-modal medical imaging, specifically optimized for the BraTS and IXI datasets. It is designed to prepare data for Transformer-based architectures (e.g., TransU-Net) by ensuring spatial and intensity consistency.

## Features
- **3D Volume Reconstruction**: Successfully converted 2D H5 slices into 3D NIfTI format.
- **RAS Orientation**: Implemented `Orientationd(axcodes = "RAS")` to resolve coordinate mismatches (Anterior/Posterior flips).
- **Isotropic Resampling**: Standardized all volumes to 1.0mm isotropic resolution using `Spacingd`.
- **Domain Gap Analysis**: Identified critical discrepancies between BraTS and IXI, specifically the presence of extracranial structures (skull/eyes) in IXI.
- **Feasibility Pivot**: Documented the shift from IXI/BraTS domain alignment to internal BraTS multi-modal analysis to prevent the "Clever Hans" effect.
- **Multi-Modal Fusion**: Automated stacking of T1, T1ce, T2, and FLAIR into unified 4-channel tensors.

## Setup
Ensure you have `miniconda` or `anaconda` installed.

1. Create the environment:
   ```bash
   conda create -n monai3d python=3.10
   conda activate monai3d
   ```

2. Install dependencies
   ```bash
   make setup
   make download_brats
   ```

## Usage
 - 01_BraTS_3D_Reconstruction_and_EDA.ipynb: Initial 3D stacking logic and alignment verification.
 - 02_IXI_and_BraTS_3D_EDA_Comparison.ipynb: Domain gap analysis between pathological (BraTS) and healthy (IXI) datasets.
 - 03_IXI_BraTS_Domain_Alignment_Feasibility_Study.ipynb: Production-grade implementation of RAS alignment and isotropic resampling along with feasibility conclusion.
 - 04_BraTS_MultiModal_Final_Prep.ipynb: The finalized production pipeline featuring 4-channel modality fusion and $N=50$ cohort generation.
