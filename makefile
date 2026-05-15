# ── config ────────────────────────────────────────────────────────────────────
REPO_URL    := https://github.com/carlosglopezjr/277B_FinalProject.git
SUBFOLDER   := Trans-U-Net
CLONE_DIR   := 277B_FinalProject
PROJECT_DIR := Trans-U-Net
VENV_DIR    := .venv
PYTHON      := python3
PIP         := $(VENV_DIR)/bin/pip
PYTHON_VENV := $(VENV_DIR)/bin/python

# ── model checkpoint IDs (Google Drive) ───────────────────────────────────────
WEIGHTS_DIR         := $(PROJECT_DIR)/pretrained_models
ID_FULL_MM          := 1WQ2ymPaY05gGs9t5blsyUtyW-RxZPMyD
ID_CNN_T1CE         := 1at5aJA_WlEscuk8xBc-4OLzYGdNQVCBc
ID_DEC_MM           := 1Sckd01HzZIqnAhLpB4TUZbd4HVmuWImM
ID_FULL_SM_T1T1CE   := 133q_MZSzh7URGeyoFsAr2RXoTLEgfdkI

# ── run defaults (override on command line) ────────────────────────────────────
# usage:
#   make run MODEL=FullTransUNet INPUT=MM
#   make run MODEL=CNN INPUT=SM MODALITY=t1ce
#   make run MODEL=ENCODER-ONLY INPUT=SM MODALITY=t1t1ce
MODEL      ?= FullTransUNet
INPUT      ?= MM
MODALITY   ?=

# valid options:
#   MODEL:    CNN | ENCODER-ONLY | DECODER-ONLY | FullTransUNet
#   INPUT:    MM (all modalities) | SM (single modality)
#   MODALITY: t1 | t1ce | flair | t1t1ce  (required when INPUT=SM)

# ── default target ─────────────────────────────────────────────────────────────
.PHONY: all
all: setup

# ── full setup: clone + venv + install ────────────────────────────────────────
.PHONY: setup
setup: clone venv install weights
	@echo ""
	@echo "✓ setup complete"
	@echo ""
	@echo "to run inference:"
	@echo "  make run MODEL=FullTransUNet INPUT=MM                    (multimodal)"
	@echo "  make run MODEL=CNN INPUT=SM MODALITY=t1ce               (single modality)"
	@echo "  make run MODEL=DECODER-ONLY INPUT=MM     				    (multimodal)"

# ── clone only the Trans-U-Net subfolder via sparse checkout ──────────────────
.PHONY: clone
clone:
	@if [ -d "$(PROJECT_DIR)" ]; then \
		echo "$(PROJECT_DIR) already exists — skipping clone"; \
	else \
		echo "cloning $(REPO_URL)..."; \
		git clone --depth=1 --recurse-submodules $(REPO_URL) _tmp_repo; \
		if [ -d "_tmp_repo/$(SUBFOLDER)" ]; then \
			cp -r _tmp_repo/$(SUBFOLDER) ./$(PROJECT_DIR); \
			rm -rf _tmp_repo; \
			echo "✓ cloned into $(PROJECT_DIR)/"; \
			echo "contents:"; \
			ls $(PROJECT_DIR)/; \
		else \
			echo "ERROR: $(SUBFOLDER) not found — repo contents:"; \
			ls _tmp_repo/; \
			rm -rf _tmp_repo; \
			exit 1; \
		fi; \
	fi

# ── create virtual environment ────────────────────────────────────────────────
.PHONY: venv
venv:
	@if [ -d "$(VENV_DIR)" ]; then \
		echo "$(VENV_DIR) already exists — skipping"; \
	else \
		echo "creating virtual environment in $(VENV_DIR)/..."; \
		$(PYTHON) -m venv $(VENV_DIR); \
		echo "✓ virtual environment created"; \
	fi

# ── install requirements ──────────────────────────────────────────────────────
.PHONY: install
install:
	@echo "installing requirements..."
	$(PIP) install --upgrade pip
	@if [ -f "requirements.txt" ]; then \
		$(PIP) install -r requirements.txt; \
	elif [ -f "$(PROJECT_DIR)/requirements.txt" ]; then \
		$(PIP) install -r $(PROJECT_DIR)/requirements.txt; \
	else \
		echo "ERROR: requirements.txt not found in ./ or $(PROJECT_DIR)/"; \
		exit 1; \
	fi
	@echo "✓ requirements installed"

# ── run inference ─────────────────────────────────────────────────────────────
.PHONY: run
run:
	@echo ""
	@echo "running inference..."
	@echo "  model:      $(MODEL)"
	@echo "  input type: $(INPUT)"
	@echo ""
	@if [ "$(INPUT)" = "SM" ] && [ -z "$(MODALITY)" ]; then \
		echo ""; \
		echo "ERROR: INPUT=SM requires MODALITY to be set."; \
		echo "  example: make run MODEL=CNN INPUT=SM MODALITY=t1ce"; \
		echo "  options: t1 | t1ce | flair | t1t1ce"; \
		echo ""; \
		exit 1; \
	fi
	@if [ -n "$(MODALITY)" ]; then \
		cd $(PROJECT_DIR) && ../$(PYTHON_VENV) test.py \
			--model $(MODEL) \
			--input_type $(INPUT) \
			--modality $(MODALITY); \
	else \
		cd $(PROJECT_DIR) && ../$(PYTHON_VENV) test.py \
			--model $(MODEL) \
			--input_type $(INPUT); \
	fi

# ── download model weights from Google Drive ──────────────────────────────────
.PHONY: weights
weights:
	@echo ""
	@echo "downloading model weights from Google Drive..."
	@mkdir -p $(WEIGHTS_DIR)
	@$(PIP) install gdown -q
	@echo ""
	@if [ -f "$(WEIGHTS_DIR)/Full_MM.pt" ]; then \
		echo "Full_MM.pt already exists — skipping"; \
	else \
		echo "downloading Full_MM.pt..."; \
		$(PYTHON_VENV) -m gdown "https://drive.google.com/uc?id=$(ID_FULL_MM)" -O $(WEIGHTS_DIR)/Full_MM.pt; \
	fi
	@if [ -f "$(WEIGHTS_DIR)/CNN_T1ce.pt" ]; then \
		echo "CNN_T1ce.pt already exists — skipping"; \
	else \
		echo "downloading CNN_T1ce.pt..."; \
		$(PYTHON_VENV) -m gdown "https://drive.google.com/uc?id=$(ID_CNN_T1CE)" -O $(WEIGHTS_DIR)/CNN_T1ce.pt; \
	fi
	@if [ -f "$(WEIGHTS_DIR)/DEC_MM.pt" ]; then \
		echo "DEC_MM.pt already exists — skipping"; \
	else \
		echo "downloading DEC_MM.pt..."; \
		$(PYTHON_VENV) -m gdown "https://drive.google.com/uc?id=$(ID_DEC_MM)" -O $(WEIGHTS_DIR)/DEC_MM.pt; \
	fi
	@if [ -f "$(WEIGHTS_DIR)/FULL_SM_T1T1CE.pt" ]; then \
		echo "FULL_SM_T1T1CE.pt already exists — skipping"; \
	else \
		echo "downloading FULL_SM_T1T1CE.pt..."; \
		$(PYTHON_VENV) -m gdown "https://drive.google.com/uc?id=$(ID_FULL_SM_T1T1CE)" -O $(WEIGHTS_DIR)/FULL_SM_T1T1CE.pt; \
	fi
	@echo ""
	@echo "✓ all weights downloaded to $(WEIGHTS_DIR)/"
	@ls -lh $(WEIGHTS_DIR)/

# ── run all 20 model/input combinations ───────────────────────────────────────
.PHONY: run-all
run-all:
	@echo "running all configurations..."
	@for model in CNN ENCODER-ONLY DECODER-ONLY FullTransUNet; do \
		echo ""; \
		echo "── $$model | MM ──────────────────"; \
		cd $(PROJECT_DIR) && ../$(PYTHON_VENV) test.py \
			--model $$model \
			--input_type MM; \
		cd ..; \
		for mod in t1 t1ce flair t1t1ce; do \
			echo ""; \
			echo "── $$model | SM | $$mod ──────────────────"; \
			cd $(PROJECT_DIR) && ../$(PYTHON_VENV) test.py \
				--model $$model \
				--input_type SM \
				--modality $$mod; \
			cd ..; \
		done \
	done

# ── sanity check ──────────────────────────────────────────────────────────────
.PHONY: check
check:
	@echo "checking installed packages..."
	@$(PYTHON_VENV) -c "import torch; print(f'torch:          {torch.__version__}')"
	@$(PYTHON_VENV) -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
	@$(PYTHON_VENV) -c "import torch; print(f'CUDA device:    {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"none\"}')"
	@$(PYTHON_VENV) -c "import numpy; print(f'numpy:          {numpy.__version__}')"
	@$(PYTHON_VENV) -c "import nibabel; print(f'nibabel:        {nibabel.__version__}')"
	@$(PYTHON_VENV) -c "import scipy; print(f'scipy:          {scipy.__version__}')"
	@$(PYTHON_VENV) -c "import matplotlib; print(f'matplotlib:     {matplotlib.__version__}')"
	@echo "✓ all core packages present"

# ── pull latest code ──────────────────────────────────────────────────────────
.PHONY: pull
pull:
	@echo "pulling latest changes..."
	@if [ -d "$(PROJECT_DIR)/.git" ]; then \
		cd $(PROJECT_DIR) && git pull; \
	else \
		echo "$(PROJECT_DIR) is not a git repo — re-clone with 'make clean clone'"; \
	fi

# ── clean everything ──────────────────────────────────────────────────────────
.PHONY: clean
clean:
	@echo "removing $(PROJECT_DIR)/ and $(VENV_DIR)/..."
	rm -rf $(PROJECT_DIR) $(VENV_DIR)
	@echo "✓ cleaned"

# ── clean venv only ───────────────────────────────────────────────────────────
.PHONY: clean-venv
clean-venv:
	@echo "removing $(VENV_DIR)/..."
	rm -rf $(VENV_DIR)
	@echo "✓ venv removed — run 'make venv install' to rebuild"

# ── help ──────────────────────────────────────────────────────────────────────
.PHONY: help
help:
	@echo ""
	@echo "MINT TransUNet — available targets:"
	@echo ""
	@echo "  setup                     clone repo, create venv, install requirements"
	@echo "  clone                     clone Trans-U-Net subfolder only"
	@echo "  venv                      create python virtual environment"
	@echo "  install                   install requirements into venv"
	@echo "  check                     verify core packages installed correctly"
	@echo ""
	@echo "  run MODEL=X INPUT=Y       run test.py with specified model and input"
	@echo "    MODEL options:          CNN | ENCODER-ONLY | DECODER-ONLY | FullTransUNet"
	@echo "    INPUT options:          t1ce | t1 | flair | t1+t1ce | all"
	@echo ""
	@echo "  weights                   download all model checkpoints from Google Drive"
	@echo "  run-all                   run all 20 model/input combinations"
	@echo "  pull                      pull latest code from GitHub"
	@echo "  clean                     remove code and venv"
	@echo "  clean-venv                remove venv only, keep code"
	@echo ""
	@echo "examples:"
	@echo "  make run MODEL=FullTransUNet INPUT=MM                    (multimodal)"
	@echo "  make run MODEL=CNN INPUT=SM MODALITY=t1ce               (single modality)"
	@echo "  make run MODEL=ENCODER-ONLY INPUT=SM MODALITY=t1t1ce    (T1+T1ce)"
	@echo ""
