import modal
from pathlib import Path

# mount the team's TransUNet source (Trans-U-Net/ at the repo root) into the Modal image.
# we reference it, we don't copy it — so Fitz's Colab setup and this stay in sync.
LOCAL_DIR = Path(__file__).parent.parent.parent / "Trans-U-Net"

image = (
    modal.Image.debian_slim(python_version="3.13")
    .pip_install(
        "torch",
        "numpy",
        "nibabel",          # read .nii.gz MRI volumes
        "ml-collections",   # used by vit_model config
        "fvcore",           # weight_init helpers
        "scipy",
        "torchio",          # augmentation
        "matplotlib",       # save training curves
    )
    # copy all the TransUNet source code into /workspace inside the image
    .add_local_dir(str(LOCAL_DIR), remote_path="/workspace", ignore=["__pycache__", "ModelOutputs", "*.ipynb", "modal_*.py"])
)

app = modal.App("277b-transunet-train", image=image)
data_vol = modal.Volume.from_name("brats2021-data", create_if_missing=True)
ckpt_vol = modal.Volume.from_name("transunet-ckpts", create_if_missing=True)


@app.function(
    gpu="A10G",
    cpu=8,
    timeout=60 * 60 * 6,
    volumes={"/data": data_vol, "/ckpt": ckpt_vol},
)
def train(
    variant: str = "CNN",           # CNN | ENCODER-ONLY | DECODER-ONLY | FULL
    epochs: int = 50,
    batches_per_epoch: int = 10,
    val_batches_per_epoch: int = 5,
    batch_size: int = 2,
    patch_d: int = 32,
    patch_h: int = 64,
    patch_w: int = 64,
    lr: float = 1e-4,
    vit_depth: int = 12,
    save_every: int = 5,
    max_cases: int | None = None,   # smoke test: limit cases
):
    import os, sys, time
    sys.path.insert(0, "/workspace")

    import torch
    from transunet3d_model import TransUNet
    from bratsdataloader import create_brats_dataloaders, BraTSDataset
    from trainer import TransUNetTrainer

    data_dir = "/data/cases"
    ckpt_dir = f"/ckpt/{variant}"
    os.makedirs(ckpt_dir, exist_ok=True)

    NUM_CLASSES = 4
    INPUT_CHANNELS = 4

    print(f"variant: {variant}")
    print(f"device: {'cuda' if torch.cuda.is_available() else 'cpu'}")
    print(f"data_dir: {data_dir}")
    print(f"ckpt_dir: {ckpt_dir}")

    trainer = TransUNetTrainer(
        output_folder=ckpt_dir,
        initial_lr=lr,
        max_num_epochs=epochs,
        num_batches_per_epoch=batches_per_epoch,
        num_val_batches_per_epoch=val_batches_per_epoch,
        fp16=True,
        save_every=save_every,
        num_classes=NUM_CLASSES,
        patch_size=(patch_d, patch_h, patch_w),
        batch_size=batch_size,
        plot_title=variant,
    )
    trainer.initialize()

    # map variant -> dataloader mode + TransUNet kwargs
    if variant == "CNN":
        mode = "CNN"
        net_kwargs = dict(is_max=False, deep_supervision=True, is_max_bottleneck_transformer=False)
    elif variant == "ENCODER-ONLY":
        mode = "CNN-Transformer"
        net_kwargs = dict(is_max=False, is_max_bottleneck_transformer=True, deep_supervision=True, vit_depth=vit_depth)
    elif variant == "DECODER-ONLY":
        mode = "CNN-Transformer"
        net_kwargs = dict(
            is_max=True, is_max_bottleneck_transformer=False, is_max_cls=True,
            is_max_ds=True, is_max_hungarian=True, mw=1.0, deep_supervision=False, vit_depth=vit_depth,
        )
    elif variant == "FULL":
        mode = "ED"
        net_kwargs = dict(
            is_max=True, is_max_cls=True, is_max_ds=True, is_max_hungarian=True, mw=1.0,
            deep_supervision=False, is_max_bottleneck_transformer=True, vit_depth=vit_depth,
        )
    else:
        raise ValueError(f"unknown variant: {variant!r}")

    tr_gen, val_gen = create_brats_dataloaders(
        mode=mode,
        data_dir=data_dir,
        patch_size=(patch_d, patch_h, patch_w),
        batch_size=batch_size,
    )

    # smoke test: limit cases before building model (reduces per-epoch wall time)
    if max_cases is not None:
        print(f"smoke test: limiting to {max_cases} cases")

    trainer.network = TransUNet(
        input_channels=INPUT_CHANNELS,
        base_num_features=32,
        num_classes=NUM_CLASSES,
        num_pool=5,
        patch_size=[patch_d, patch_h, patch_w],
        **net_kwargs,
    ).to(trainer.device)

    trainer.optimizer = torch.optim.AdamW(
        trainer.network.parameters(), lr=trainer.initial_lr, weight_decay=1e-4
    )

    t0 = time.time()
    trainer.run_training(tr_gen, val_gen)
    ckpt_vol.commit()
    print(f"training finished in {time.time()-t0:.1f}s")
    return {"variant": variant, "ckpt_dir": ckpt_dir, "epochs": epochs}


@app.local_entrypoint()
def main(
    variant: str = "CNN",
    epochs: int = 5,
    batches: int = 5,
    val_batches: int = 2,
    smoke: bool = True,
):
    """Quick smoke test by default. For real run: --no-smoke --epochs 50 --batches 10."""
    if smoke:
        print("SMOKE TEST MODE: 5 epochs, 5 batches/epoch, 2 val batches/epoch")
    result = train.remote(
        variant=variant,
        epochs=epochs,
        batches_per_epoch=batches,
        val_batches_per_epoch=val_batches,
    )
    print(result)
