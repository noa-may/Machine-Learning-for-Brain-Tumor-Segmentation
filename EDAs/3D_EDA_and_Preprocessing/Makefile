{
 "cells": [
  {
   "cell_type": "raw",
   "id": "f962204e-0cd3-439d-adf0-4a8f6b592ea5",
   "metadata": {},
   "source": [
    "# Variables\n",
    "ENV_NAME = monai3d\n",
    "PYTHON = python3\n",
    "\n",
    ".PHONY: help setup download_brats clean_temp clean clean_all\n",
    "\n",
    "help:\n",
    "\t@echo \"BraTS/IXI Pipeline - Available commands:\"\n",
    "\t@echo \"  make setup          - Install all dependencies in $(ENV_NAME)\"\n",
    "\t@echo \"  make download_brats - Automated BraTS 2020 fetch via kagglehub\"\n",
    "\t@echo \"  make clean_temp     - Remove IXI and BraTS download artifacts\"\n",
    "\t@echo \"  make clean          - Remove python cache and notebook checkpoints\"\n",
    "\t@echo \"  make clean_all      - WIPE ALL reconstructed 3D volumes and datasets\"\n",
    "\n",
    "setup:\n",
    "\t@if [ \"$$CONDA_DEFAULT_ENV\" != \"$(ENV_NAME)\" ]; then \\\n",
    "\t\techo \"Error: Activate $(ENV_NAME) first.\"; \\\n",
    "\t\texit 1; \\\n",
    "\tfi\n",
    "\tpip install -r requirements.txt\n",
    "\n",
    "download_brats:\n",
    "\t@if [ \"$$CONDA_DEFAULT_ENV\" != \"$(ENV_NAME)\" ]; then \\\n",
    "\t\techo \"Error: Activate $(ENV_NAME) first.\"; \\\n",
    "\t\texit 1; \\\n",
    "\tfi\n",
    "\t$(PYTHON) -c \"import kagglehub; kagglehub.dataset_download('awsaf49/brats2020-training-data')\"\n",
    "\n",
    "# Cleans temporary raw artifacts\n",
    "clean_temp:\n",
    "\trm -rf ixi_raw\n",
    "\trm -f T1.tar T2.tar\n",
    "\t@echo \"Temporary artifacts (IXI and early BraTS) removed.\"\n",
    "\n",
    "# Standard cleanup for code health\n",
    "clean:\n",
    "\tfind . -type d -name \"__pycache__\" -exec rm -rf {} +\n",
    "\trm -rf .ipynb_checkpoints\n",
    "\t@echo \"Python cache and notebook checkpoints cleared.\"\n",
    "\n",
    "# The \"Reset\" button for the 3D data pipeline\n",
    "clean_all: clean clean_temp\n",
    "\trm -rf nifti_volumes_3d\n",
    "\trm -rf brats_2020_production_3d\n",
    "\t@echo \"All reconstructed volumes (BraTS & IXI) have been deleted.\""
   ]
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python (monai3d)",
   "language": "python",
   "name": "monai3d"
  },
  "language_info": {
   "codemirror_mode": {
    "name": "ipython",
    "version": 3
   },
   "file_extension": ".py",
   "mimetype": "text/x-python",
   "name": "python",
   "nbconvert_exporter": "python",
   "pygments_lexer": "ipython3",
   "version": "3.10.20"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 5
}
