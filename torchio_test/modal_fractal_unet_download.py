import modal

image = (
    modal.Image.debian_slim(python_version="3.13")
    .pip_install("kagglehub", "h5py", "numpy")
)

app = modal.App("277b-fractal-unet-download", image=image)
data_vol = modal.Volume.from_name("brats-data", create_if_missing=True)
kaggle_secret = modal.Secret.from_name("kaggle-auth")


@app.function(
    volumes={"/data": data_vol},
    secrets=[kaggle_secret],
    timeout=60 * 60,
    cpu=4,
    memory=8192,
)
def download_brats():
    import os, shutil, glob
    import kagglehub

    target = "/data/slices"
    os.makedirs(target, exist_ok=True)

    existing = glob.glob(f"{target}/*.h5")
    if len(existing) > 1000:
        print(f"already have {len(existing)} slices at {target}, skipping download")
        return {"n_slices": len(existing), "target": target, "skipped": True}

    print("downloading awsaf49/brats2020-training-data from kaggle...")
    path = kagglehub.dataset_download("awsaf49/brats2020-training-data")
    print("download complete:", path)

    candidates = []
    for root, _dirs, files in os.walk(path):
        for f in files:
            if f.endswith(".h5"):
                candidates.append(os.path.join(root, f))
    print(f"found {len(candidates)} .h5 files")

    for src in candidates:
        dst = os.path.join(target, os.path.basename(src))
        if not os.path.exists(dst):
            shutil.copy2(src, dst)

    data_vol.commit()
    n = len(glob.glob(f"{target}/*.h5"))
    print(f"{n} slices now at {target}")
    return {"n_slices": n, "target": target, "skipped": False}


@app.local_entrypoint()
def main():
    result = download_brats.remote()
    print(result)
