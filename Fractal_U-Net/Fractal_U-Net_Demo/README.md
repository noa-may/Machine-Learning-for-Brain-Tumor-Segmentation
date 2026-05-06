# Fractal U-Net Demo

Brain Tumor Segmentation from MRI Images

## Overview

This demo package provides a pretrained Fractal U-Net model for brain tumor segmentation on MRI data.
A small sample dataset of **5 MRI files** is included so the model can be run immediately without any external downloads.

---

## How to Run

### 1. Navigate to the Project Folder

Open a terminal and move into the project directory:

```bash
cd /path/to/Fractal_U_Net_Demo
```

---

### 2. Reset the Environment


```bash
make reset
```

Note: This removes any previous virtual environment and output files.

---

### 3. Set Up the Environment

```bash
make setup
```

This will:

* Create a new Python virtual environment
* Install all required dependencies

---

### 4. Run the Model

```bash
make run
```

This will:

* Load the pretrained model
* Run inference on the provided MRI sample data
* Generate segmentation outputs
* Automatically open the resulting images

---

## Sample Data

The `sample_data/` directory contains **5 MRI scans** included specifically for demonstration purposes.
These files allow the model to be executed immediately without requiring dataset downloads or preprocessing.

---

## Output

Generated segmentation masks will be saved in the `outputs/` directory.
All output images will automatically open in Preview for easy viewing.

---

## File Structure

```text
Fractal_U_Net_Demo/
├── Makefile
├── README.md
├── requirements.txt
├── run_fractal_U_net.py
├── model.py
├── sample_data/
├── weights/
├── outputs/
```

---

## Notes

* This demo uses a pretrained model for quick evaluation and visualization
* No training is required to run this package
* Designed for ease of use and reproducibility

---
