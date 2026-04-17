import modal

# same python version as my local kernel so serialized functions work (Modal requirement)
image = (
    modal.Image.debian_slim(python_version="3.13")
    .pip_install(
        "torchio",   # data augmentation for medical imaging
        "torch",     # pytorch
        "numpy",
        "h5py",      # read the slice files
        "matplotlib",  # save training curves as PNGs to the volume
    )
)

app = modal.App("277b-fractal-unet-train", image=image)

# read-only access to the dataset we downloaded in step 1
data_vol = modal.Volume.from_name("brats-data", create_if_missing=True)
# read-write access for saving the best checkpoint
ckpt_vol = modal.Volume.from_name("fractal-ckpts", create_if_missing=True)

model_src = '''
import torch
import torch.nn as nn


class FractalBlock(nn.Module):
    """Three parallel conv paths of different depths, fused by a 1x1 conv."""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        # path 1: shallow — one conv
        self.p1 = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch), nn.ReLU(),
        )
        # path 2: medium — two convs
        self.p2 = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch), nn.ReLU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch), nn.ReLU(),
        )
        # path 3: deep — three convs
        self.p3 = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch), nn.ReLU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch), nn.ReLU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch), nn.ReLU(),
        )
        # 1x1 conv to fuse 3 paths (3*out_ch channels) back to out_ch
        self.fuse = nn.Conv2d(out_ch * 3, out_ch, 1)

    def forward(self, x):
        a = self.p1(x); b = self.p2(x); c = self.p3(x)
        # concat along channel dim, then fuse
        return self.fuse(torch.cat([a, b, c], dim=1))


class FractalUNet(nn.Module):
    """2D U-Net variant using fractal blocks instead of standard double-conv."""
    def __init__(self):
        super().__init__()
        # encoder: downsample twice, feature count doubles each level
        self.enc1 = FractalBlock(4, 16);  self.pool1 = nn.MaxPool2d(2)
        self.enc2 = FractalBlock(16, 32); self.pool2 = nn.MaxPool2d(2)
        # bottleneck: widest feature count
        self.bottleneck = FractalBlock(32, 64)
        # decoder: upsample twice, concat skip connections from encoder
        self.up2 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.dec2 = FractalBlock(64, 32)  # 64 = 32 (from up) + 32 (skip from enc2)
        self.up1 = nn.ConvTranspose2d(32, 16, 2, stride=2)
        self.dec1 = FractalBlock(32, 16)  # 32 = 16 (from up) + 16 (skip from enc1)
        # final 1x1 conv to 3-channel logit map (BraTS regions: ET, TC, WT)
        # multi-label, not mutually exclusive (TC is a subset of WT, etc.)
        self.out = nn.Conv2d(16, 3, 1)

    def forward(self, x):
        # encoder path — save features for skip connections
        e1 = self.enc1(x); p1 = self.pool1(e1)
        e2 = self.enc2(p1); p2 = self.pool2(e2)
        # bottom of the U
        b = self.bottleneck(p2)
        # decoder path — upsample, concat skip, fractal block
        u2 = torch.cat([self.up2(b), e2], dim=1); d2 = self.dec2(u2)
        u1 = torch.cat([self.up1(d2), e1], dim=1); d1 = self.dec1(u1)
        # final logit (no sigmoid here — BCEWithLogitsLoss does it internally)
        return self.out(d1)
'''

dataset_src = '''
import os
import glob
import h5py
import numpy as np
import torch
import torchio as tio
from torch.utils.data import Dataset


def _minmax(x, eps=1e-8):
    """Scale a tensor to [0, 1]. eps avoids divide-by-zero on empty slices."""
    lo, hi = x.min(), x.max()
    return (x - lo) / (hi - lo + eps)


class BratsSliceDataset(Dataset):
    """One h5 file per slice. Optionally applies torchio augmentation."""

    def __init__(self, slice_paths, augment=False):
        self.paths = list(slice_paths)
        self.augment = augment

        # spatial transforms — apply to image AND mask (they have to stay aligned)
        spatial = tio.Compose([
            tio.RandomFlip(axes=(0, 1)),          # flip along x or y axis
            tio.RandomAffine(scales=0.1, degrees=10),  # small zoom + rotation
        ])

        # intensity transforms — image only (corrupting a label map is bad)
        intensity = tio.Compose([
            tio.RandomNoise(std=0.05),            # gaussian noise
            tio.RandomBiasField(),                # mri bias field artifact
            tio.RandomGamma(log_gamma=0.3),       # brightness variation
            tio.RescaleIntensity(out_min_max=(0, 1)),  # final normalize
        ], include=["image"])  # the include=[...] is what protects the label

        self.transforms = tio.Compose([spatial, intensity])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        # load the h5 fresh each time — h5py objects don't pickle well for dataloader workers
        with h5py.File(self.paths[i], "r") as f:
            img = np.asarray(f["image"][:], dtype=np.float32)  # (H, W, 4)
            msk = np.asarray(f["mask"][:],  dtype=np.float32)  # (H, W, 3)

        # normalize each of the 4 modalities independently
        img = np.stack([_minmax(img[..., c]) for c in range(img.shape[-1])], axis=-1)
        # (H, W, 4) -> (4, H, W) for pytorch
        img = np.transpose(img, (2, 0, 1))

        # build 3-channel multi-label mask using standard BraTS regions
        # awsaf49/brats2020 h5 layout: mask[..., 0]=NCR, mask[..., 1]=ED, mask[..., 2]=ET
        #   ET (Enhancing Tumor) = ET channel
        #   TC (Tumor Core)      = NCR OR ET
        #   WT (Whole Tumor)     = NCR OR ED OR ET
        et = (msk[..., 2] > 0).astype(np.float32)
        tc = ((msk[..., 0] + msk[..., 2]) > 0).astype(np.float32)
        wt = ((msk[..., 0] + msk[..., 1] + msk[..., 2]) > 0).astype(np.float32)
        msk = np.stack([et, tc, wt], axis=0)   # (3, H, W)

        img_t = torch.from_numpy(img).float()
        msk_t = torch.from_numpy(msk).float()   # (3, H, W)

        if self.augment:
            # torchio wants (C, H, W, D) — we\\'re 2D so add a fake depth=1
            subject = tio.Subject(
                image=tio.ScalarImage(tensor=img_t.unsqueeze(-1)),
                label=tio.LabelMap(tensor=msk_t.unsqueeze(-1)),       # (3, H, W, 1)
            )
            out = self.transforms(subject)
            img_t = out.image.data.squeeze(-1)
            msk_t = out.label.data.squeeze(-1)                        # (3, H, W)

        return img_t, msk_t
'''

@app.function(
    cpu=2,
    timeout=60 * 10,
    volumes={"/data": data_vol, "/ckpt": ckpt_vol},
)
def _scan_shard(paths: list[str]) -> list[str]:
    """Worker: scan a shard of slice paths, return those with non-empty masks."""
    import h5py, numpy as np
    kept = []
    for p in paths:
        try:
            with h5py.File(p, "r") as f:
                if np.asarray(f["mask"][:], dtype=np.float32).sum() > 0:
                    kept.append(p)
        except Exception:
            pass
    return kept


@app.function(
    cpu=4,
    timeout=60 * 60,
    volumes={"/data": data_vol, "/ckpt": ckpt_vol},
)
def build_nonempty_cache(slice_dir: str = "/data/slices", shard_size: int = 2000):
    """One-shot: scan all slices in parallel across many containers, cache the non-empty list."""
    import os, time, glob
    cache_path = "/ckpt/nonempty_paths.txt"
    if os.path.exists(cache_path):
        with open(cache_path) as f:
            existing = [l.strip() for l in f if l.strip()]
        print(f"cache already exists with {len(existing)} paths")
        return len(existing)

    all_paths = sorted(glob.glob(f"{slice_dir}/*.h5"))
    print(f"sharding {len(all_paths)} slices into chunks of {shard_size}")
    shards = [all_paths[i:i + shard_size] for i in range(0, len(all_paths), shard_size)]
    print(f"dispatching {len(shards)} shards across Modal containers...")

    t0 = time.time()
    kept = []
    # .map() runs each shard on its own container — Modal auto-scales
    for i, shard_kept in enumerate(_scan_shard.map(shards)):
        kept.extend(shard_kept)
        print(f"  shard {i+1}/{len(shards)} done ({time.time()-t0:.1f}s, {len(kept)} kept so far)")

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    with open(cache_path, "w") as f:
        for p in kept:
            f.write(p + "\n")
    ckpt_vol.commit()
    print(f"cached {len(kept)}/{len(all_paths)} non-empty paths to {cache_path} in {time.time()-t0:.1f}s")
    return len(kept)


@app.function(
    gpu="T4",                                               # cheapest gpu, good for 2d
    cpu=8,                                                  # for parallel mask scan + dataloader workers
    timeout=60 * 60 * 10,                                   # 10hr max per run
    volumes={"/data": data_vol, "/ckpt": ckpt_vol},          # mount both volumes
)
def train(
    slice_dir: str = "/data/slices",
    epochs: int = 20,
    batch_size: int = 16,
    lr: float = 1e-4,
    val_frac: float = 0.1,              # 10% held out for validation
    num_workers: int = 4,               # dataloader parallelism
    max_train_samples: int | None = None,  # set this to e.g. 500 for quick smoke tests
    keep_nonempty_only: bool = True,    # drop all-background slices (usually True)
    resume_from: str | None = None,     # path to checkpoint to resume from (e.g. "/ckpt/fractal_unet_best.pt")
):
    import os, time, glob
    import h5py
    import numpy as np
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader

    # materialize the model + dataset classes from their source strings
    exec(model_src, globals())
    exec(dataset_src, globals())

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    # step 1: find all slice files
    all_paths = sorted(glob.glob(f"{slice_dir}/*.h5"))
    print(f"total slice files: {len(all_paths)}")
    if len(all_paths) == 0:
        raise RuntimeError(f"no h5 files at {slice_dir}. run the download notebook first.")

    # step 2: filter to tumor-containing slices (optional but helps a lot)
    # cached on the ckpt volume — first run scans in parallel, subsequent runs read the list
    if keep_nonempty_only:
        cache_path = "/ckpt/nonempty_paths.txt"
        if os.path.exists(cache_path):
            with open(cache_path) as f:
                kept = [line.strip() for line in f if line.strip()]
            # intersect with current files in case the volume changed
            kept = [p for p in kept if os.path.exists(p)]
            print(f"loaded {len(kept)} non-empty slice paths from cache")
        else:
            from concurrent.futures import ThreadPoolExecutor
            def _has_tumor(p):
                try:
                    with h5py.File(p, "r") as f:
                        return p if np.asarray(f["mask"][:], dtype=np.float32).sum() > 0 else None
                except Exception:
                    return None
            print(f"scanning {len(all_paths)} slices for non-empty masks...")
            t0 = time.time()
            kept = []
            with ThreadPoolExecutor(max_workers=16) as ex:
                for i, res in enumerate(ex.map(_has_tumor, all_paths, chunksize=64)):
                    if res is not None:
                        kept.append(res)
                    if (i + 1) % 5000 == 0:
                        print(f"  scanned {i+1}/{len(all_paths)} ({time.time()-t0:.1f}s)")
            print(f"scan finished in {time.time()-t0:.1f}s")
            os.makedirs(os.path.dirname(cache_path), exist_ok=True)
            with open(cache_path, "w") as f:
                for p in kept:
                    f.write(p + "\n")
            ckpt_vol.commit()
            print(f"cached {len(kept)} paths to {cache_path}")
        print(f"slices with non-empty masks: {len(kept)} / {len(all_paths)}")
        all_paths = kept

    # step 3: reproducible 90/10 train/val split
    rng = np.random.default_rng(0)  # fixed seed = same split every run
    perm = rng.permutation(len(all_paths))
    n_val = max(1, int(len(all_paths) * val_frac))
    val_paths   = [all_paths[i] for i in perm[:n_val]]
    train_paths = [all_paths[i] for i in perm[n_val:]]
    if max_train_samples is not None:
        train_paths = train_paths[:max_train_samples]
    print(f"train {len(train_paths)}  val {len(val_paths)}")

    # step 4: build dataset + dataloader
    # IMPORTANT: augment=True on train, augment=False on val (don't augment your eval!)
    train_ds = BratsSliceDataset(train_paths, augment=True)
    val_ds   = BratsSliceDataset(val_paths,   augment=False)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=num_workers, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    # step 5: model + optimizer + losses
    model = FractalUNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    bce = nn.BCEWithLogitsLoss()  # wants raw logits, does sigmoid internally

    # load resumed state now that model exists
    if _resume_state is not None:
        model.load_state_dict(_resume_state["model"])
        start_epoch = _resume_state.get("epoch", 0) + 1
        best_dice = _resume_state.get("val_dice", -1.0)
        if "history" in _resume_state:
            history = _resume_state["history"]
        print(f"resumed at epoch {start_epoch} with best_dice={best_dice:.4f}")

    # logits/target shape: (B, 3, H, W) — 3 BraTS regions (ET, TC, WT)
    def dice_loss(logits, target, eps=1e-6):
        # per-pixel sigmoid, per-channel dice, mean over channels
        p = torch.sigmoid(logits)                           # (B, 3, H, W)
        inter = (p * target).sum(dim=(2, 3))                # (B, 3)
        union = p.sum(dim=(2, 3)) + target.sum(dim=(2, 3))
        return 1 - ((2 * inter + eps) / (union + eps)).mean()

    def dice_score_per_region(logits, target, thr=0.5, eps=1e-6):
        # returns tensor (3,) with dice for ET / TC / WT
        p = (torch.sigmoid(logits) > thr).float()
        inter = (p * target).sum(dim=(0, 2, 3))             # sum over batch + spatial
        union = p.sum(dim=(0, 2, 3)) + target.sum(dim=(0, 2, 3))
        return ((2 * inter + eps) / (union + eps))          # (3,)

    # track metrics — per-region dice (ET, TC, WT) plus mean
    history = {
        "train_loss": [], "val_loss": [],
        "val_dice_mean": [], "val_dice_et": [], "val_dice_tc": [], "val_dice_wt": [],
    }
    best_dice = -1.0
    start_epoch = 0
    os.makedirs("/ckpt", exist_ok=True)
    ckpt_path = "/ckpt/fractal_unet_best.pt"

    # resume from a prior checkpoint if requested
    if resume_from:
        print(f"resuming from {resume_from}")
        state = torch.load(resume_from, map_location=device, weights_only=False)
        # we build the model below, so stash the state and load it after construction
        _resume_state = state
    else:
        _resume_state = None

    # save the val paths so eval notebook can use the SAME held-out set
    val_paths_path = "/ckpt/val_paths.txt"
    with open(val_paths_path, "w") as f:
        for p in val_paths:
            f.write(p + "\n")
    ckpt_vol.commit()

    # --- main training loop ---
    for epoch in range(start_epoch, epochs):
        # ===== TRAIN =====
        model.train()
        t0 = time.time()
        tot = 0.0; nb = 0
        for x, y in train_loader:
            x = x.to(device, non_blocking=True); y = y.to(device, non_blocking=True)   # y: (B, 3, H, W)
            optimizer.zero_grad()
            logits = model(x)                                                          # (B, 3, H, W)
            # 50/50 BCE + dice — BCE on logits vs multi-label target, dice per-channel
            loss = 0.5 * bce(logits, y) + 0.5 * dice_loss(logits, y)
            loss.backward(); optimizer.step()
            tot += loss.item(); nb += 1
        train_loss = tot / max(1, nb)

        # ===== VAL =====
        model.eval()
        vtot = 0.0; vnb = 0
        dice_accum = torch.zeros(3, device=device)    # (3,) per-region running sum
        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(device); y = y.to(device)
                logits = model(x)
                vl = 0.5 * bce(logits, y) + 0.5 * dice_loss(logits, y)
                vtot += vl.item(); vnb += 1
                dice_accum += dice_score_per_region(logits, y)
        val_loss = vtot / max(1, vnb)
        per_region = (dice_accum / max(1, vnb)).tolist()   # [et, tc, wt]
        val_dice_et, val_dice_tc, val_dice_wt = per_region
        val_dice_mean = sum(per_region) / 3.0

        # log + store
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_dice_mean"].append(val_dice_mean)
        history["val_dice_et"].append(val_dice_et)
        history["val_dice_tc"].append(val_dice_tc)
        history["val_dice_wt"].append(val_dice_wt)
        print(f"epoch {epoch+1:02d}/{epochs}  train {train_loss:.4f}  val {val_loss:.4f}  "
              f"dice(ET/TC/WT) {val_dice_et:.3f}/{val_dice_tc:.3f}/{val_dice_wt:.3f}  "
              f"mean {val_dice_mean:.4f}  ({time.time()-t0:.1f}s)")

        # save only when mean dice improves — so we always have the best model
        if val_dice_mean > best_dice:
            best_dice = val_dice_mean
            torch.save({
                "model": model.state_dict(), "epoch": epoch,
                "val_dice_mean": val_dice_mean,
                "val_dice_et": val_dice_et, "val_dice_tc": val_dice_tc, "val_dice_wt": val_dice_wt,
                "history": history,
            }, ckpt_path)
            ckpt_vol.commit()
            print(f"  saved {ckpt_path} (mean dice {val_dice_mean:.4f})")

        # save curves + history every epoch so partial runs still produce plots
        import json as _json
        import matplotlib as _mpl
        _mpl.use("Agg")
        import matplotlib.pyplot as _plt
        with open("/ckpt/training_history.json", "w") as _f:
            _json.dump(history, _f, indent=2)
        _ep_axis = range(1, len(history["train_loss"]) + 1)
        _fig, _axes = _plt.subplots(1, 2, figsize=(12, 4))
        _axes[0].plot(_ep_axis, history["train_loss"], label="train")
        _axes[0].plot(_ep_axis, history["val_loss"],   label="val")
        _axes[0].set_xlabel("epoch"); _axes[0].set_ylabel("loss")
        _axes[0].set_title("bce + dice loss"); _axes[0].legend(); _axes[0].grid(True, alpha=0.3)
        _axes[1].plot(_ep_axis, history["val_dice"], color="tab:green")
        _axes[1].set_xlabel("epoch"); _axes[1].set_ylabel("dice")
        _axes[1].set_title("val dice"); _axes[1].grid(True, alpha=0.3)
        _plt.tight_layout()
        _plt.savefig("/ckpt/training_curves.png", dpi=120)
        _plt.close(_fig)
        ckpt_vol.commit()

    import json
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with open("/ckpt/training_history.json", "w") as f:
        json.dump(history, f, indent=2)

    ep_axis = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(ep_axis, history["train_loss"], label="train")
    axes[0].plot(ep_axis, history["val_loss"],   label="val")
    axes[0].set_xlabel("epoch"); axes[0].set_ylabel("loss")
    axes[0].set_title("bce + dice loss"); axes[0].legend(); axes[0].grid(True, alpha=0.3)
    axes[1].plot(ep_axis, history["val_dice"], color="tab:green")
    axes[1].set_xlabel("epoch"); axes[1].set_ylabel("dice")
    axes[1].set_title("val dice"); axes[1].grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("/ckpt/training_curves.png", dpi=120)
    plt.close(fig)
    ckpt_vol.commit()
    print("saved /ckpt/training_curves.png and /ckpt/training_history.json")

    return {
        "history": history,
        "best_dice": best_dice,
        "ckpt_path": ckpt_path,
        "n_train": len(train_paths),
        "n_val": len(val_paths),
    }


@app.local_entrypoint()
def main(epochs: int = 1, batch_size: int = 16, lr: float = 1e-4, smoke: int = 200, filter_masks: bool = False, resume_from: str = ""):
    # smoke <= 0 means "use all training samples"
    max_samples = None if smoke <= 0 else smoke
    result = train.remote(
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        max_train_samples=max_samples,
        keep_nonempty_only=filter_masks,
        resume_from=resume_from or None,
    )
    print(result)


@app.local_entrypoint()
def prep_cache():
    n = build_nonempty_cache.remote()
    print(f"done: cached {n} non-empty slice paths")
