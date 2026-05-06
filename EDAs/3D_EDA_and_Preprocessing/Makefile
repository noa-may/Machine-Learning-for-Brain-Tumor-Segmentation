# Variables
ENV_NAME = monai3d
PYTHON = python3
SCRIPT = brats_pipeline.py

.PHONY: help setup production download_brats clean_temp clean clean_all

help:
	@echo "BraTS/IXI Pipeline - Available commands:"
	@echo "  make setup          - Install all dependencies in $(ENV_NAME)"
	@echo "  make production     - Run the full 3D reconstruction and MONAI pipeline"
	@echo "  make download_brats - Automated BraTS 2020 fetch via kagglehub"
	@echo "  make clean_temp     - Remove IXI and BraTS download artifacts"
	@echo "  make clean          - Remove python cache and notebook checkpoints"
	@echo "  make clean_all      - WIPE ALL reconstructed volumes and processed tensors"

setup:
	@if [ "$$CONDA_DEFAULT_ENV" != "$(ENV_NAME)" ]; then \
		echo "Error: Activate $(ENV_NAME) first."; \
		exit 1; \
	fi
	pip install -r requirements.txt

# Run the Production Pipeline
# Usage: make production LIMIT=50
LIMIT ?= 50
production:
	@if [ "$$CONDA_DEFAULT_ENV" != "$(ENV_NAME)" ]; then \
		echo "Error: Activate $(ENV_NAME) first."; \
		exit 1; \
	fi
	$(PYTHON) $(SCRIPT) --limit $(LIMIT)

download_brats:
	@if [ "$$CONDA_DEFAULT_ENV" != "$(ENV_NAME)" ]; then \
		echo "Error: Activate $(ENV_NAME) first."; \
		exit 1; \
	fi
	$(PYTHON) -c "import kagglehub; kagglehub.dataset_download('awsaf49/brats2020-training-data')"

clean_temp:
	rm -rf ixi_raw
	rm -f T1.tar T2.tar
	@echo "Temporary artifacts (IXI and early BraTS) removed."

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	rm -rf .ipynb_checkpoints
	@echo "Python cache and notebook checkpoints cleared."

clean_all: clean clean_temp
	rm -rf nifti_volumes_3d
	rm -rf brats_production_output
	@echo "All reconstructed volumes and processed tensors have been deleted."