import modal

image = (
    modal.Image.debian_slim(python_version="3.13")
    .pip_install("kagglehub", "numpy")
)

app = modal.App("277b-transunet-download", image=image)
data_vol = modal.Volume.from_name("brats2021-data", create_if_missing=True)
kaggle_secret = modal.Secret.from_name("kaggle-auth")


@app.function(
    volumes={"/data": data_vol},
    secrets=[kaggle_secret],
    timeout=60 * 60 * 2,
    cpu=4,
    memory=8192,
)
def download_brats2021():
    """Pull BraTS2021 from Kaggle, reorganize into per-case folders, commit to volume."""
    import os, shutil, glob
    import kagglehub

    target = "/data/cases"
    os.makedirs(target, exist_ok=True)

    existing = [d for d in os.listdir(target) if os.path.isdir(os.path.join(target, d))]
    if len(existing) > 100:
        print(f"already have {len(existing)} cases at {target}, skipping download")
        return {"n_cases": len(existing), "target": target, "skipped": True}

    print("downloading dschettler8845/brats-2021-task1 from kaggle...")
    path = kagglehub.dataset_download("dschettler8845/brats-2021-task1")
    print("download complete:", path)

    # reorganize flat .nii.gz files into per-case folders
    # BraTS file naming: BraTS2021_{id}_{modality}.nii.gz
    nii_files = []
    for root, _dirs, files in os.walk(path):
        for f in files:
            if f.endswith(".nii.gz"):
                nii_files.append(os.path.join(root, f))
    print(f"found {len(nii_files)} .nii.gz files")

    for src in nii_files:
        fname = os.path.basename(src)
        parts = fname.replace(".nii.gz", "").split("_")
        case_name = "_".join(parts[:2])  # e.g. BraTS2021_00000
        case_dir = os.path.join(target, case_name)
        os.makedirs(case_dir, exist_ok=True)
        dst = os.path.join(case_dir, fname)
        if not os.path.exists(dst):
            shutil.copy2(src, dst)

    data_vol.commit()
    cases = [d for d in os.listdir(target) if os.path.isdir(os.path.join(target, d))]
    print(f"{len(cases)} cases now at {target}")
    return {"n_cases": len(cases), "target": target, "skipped": False}


@app.local_entrypoint()
def main():
    result = download_brats2021.remote()
    print(result)
