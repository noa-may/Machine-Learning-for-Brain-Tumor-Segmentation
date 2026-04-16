import modal

# same python version as my local kernel so serialized functions work (Modal requirement)
image = (
    modal.Image.debian_slim(python_version="3.13")
    .pip_install(
        "torchio",   # data augmentation for medical imaging
        "torch",     # pytorch
        "numpy",
        "h5py",      # read the slice files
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
        # final 1x1 conv to 1-channel logit map (binary: tumor vs. no tumor)
        self.out = nn.Conv2d(16, 1, 1)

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
        # collapse 3-class mask into binary: any tumor class = 1, else 0
        msk = (msk.sum(axis=-1) > 0).astype(np.float32)

        img_t = torch.from_numpy(img).float()
        msk_t = torch.from_numpy(msk).float()

        if self.augment:
            # torchio wants (C, H, W, D) — we\\'re 2D so add a fake depth=1
            subject = tio.Subject(
                image=tio.ScalarImage(tensor=img_t.unsqueeze(-1)),
                label=tio.LabelMap(tensor=msk_t.unsqueeze(0).unsqueeze(-1)),
            )
            out = self.transforms(subject)
            # drop the fake depth dim back off
            img_t = out.image.data.squeeze(-1)
            msk_t = out.label.data.squeeze(-1).squeeze(0)

        return img_t, msk_t
'''

@app.function(
    gpu="T4",                                               # cheapest gpu, good for 2d
    timeout=60 * 60 * 4,                                    # 4hr max per run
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
    if keep_nonempty_only:
        kept = []
        for p in all_paths:
            try:
                with h5py.File(p, "r") as f:
                    msk = np.asarray(f["mask"][:], dtype=np.float32)
                if msk.sum() > 0:
                    kept.append(p)
            except Exception:
                pass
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

    def dice_loss(logits, target, eps=1e-6):
        # differentiable dice — uses sigmoid probs, not thresholded mask
        p = torch.sigmoid(logits).squeeze(1)
        inter = (p * target).sum(dim=(1, 2))
        union = p.sum(dim=(1, 2)) + target.sum(dim=(1, 2))
        return 1 - ((2 * inter + eps) / (union + eps)).mean()

    def dice_score(logits, target, thr=0.5, eps=1e-6):
        # non-differentiable dice for METRIC reporting (thresholds at 0.5)
        p = (torch.sigmoid(logits).squeeze(1) > thr).float()
        inter = (p * target).sum(dim=(1, 2))
        union = p.sum(dim=(1, 2)) + target.sum(dim=(1, 2))
        return ((2 * inter + eps) / (union + eps)).mean().item()

    # track metrics so we can plot curves at the end
    history = {"train_loss": [], "val_loss": [], "val_dice": []}
    best_dice = -1.0
    os.makedirs("/ckpt", exist_ok=True)
    ckpt_path = "/ckpt/fractal_unet_best.pt"

    # save the val paths so eval notebook can use the SAME held-out set
    val_paths_path = "/ckpt/val_paths.txt"
    with open(val_paths_path, "w") as f:
        for p in val_paths:
            f.write(p + "\n")
    ckpt_vol.commit()

    # --- main training loop ---
    for epoch in range(epochs):
        # ===== TRAIN =====
        model.train()
        t0 = time.time()
        tot = 0.0; nb = 0
        for x, y in train_loader:
            x = x.to(device, non_blocking=True); y = y.to(device, non_blocking=True)
            optimizer.zero_grad()
            logits = model(x)
            # 50/50 BCE + dice — combines pixel-level + overlap objectives
            loss = 0.5 * bce(logits.squeeze(1), y) + 0.5 * dice_loss(logits, y)
            loss.backward(); optimizer.step()
            tot += loss.item(); nb += 1
        train_loss = tot / max(1, nb)

        # ===== VAL =====
        model.eval()
        vtot = 0.0; vnb = 0; vdice = 0.0
        with torch.no_grad():   # no gradients during eval — saves memory + time
            for x, y in val_loader:
                x = x.to(device); y = y.to(device)
                logits = model(x)
                vl = 0.5 * bce(logits.squeeze(1), y) + 0.5 * dice_loss(logits, y)
                vtot += vl.item(); vnb += 1
                vdice += dice_score(logits, y)
        val_loss = vtot / max(1, vnb); val_dice = vdice / max(1, vnb)

        # log + store
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_dice"].append(val_dice)
        print(f"epoch {epoch+1:02d}/{epochs}  train {train_loss:.4f}  val {val_loss:.4f}  dice {val_dice:.4f}  ({time.time()-t0:.1f}s)")

        # save only when val dice improves — so we always have the best model
        if val_dice > best_dice:
            best_dice = val_dice
            torch.save({"model": model.state_dict(), "epoch": epoch, "val_dice": val_dice}, ckpt_path)
            ckpt_vol.commit()   # CRITICAL: commit or the file doesn't persist!
            print(f"  saved {ckpt_path} (dice {val_dice:.4f})")

    return {
        "history": history,
        "best_dice": best_dice,
        "ckpt_path": ckpt_path,
        "n_train": len(train_paths),
        "n_val": len(val_paths),
    }


@app.local_entrypoint()
def main(epochs: int = 1, batch_size: int = 16, lr: float = 1e-4, smoke: int = 200, filter_masks: bool = False):
    result = train.remote(
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        max_train_samples=smoke,
        keep_nonempty_only=filter_masks,
    )
    print(result)
