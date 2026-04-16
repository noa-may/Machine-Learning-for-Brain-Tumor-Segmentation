# modal_torchio_subject_test.py
# tests torchio on a BraTS-shaped subject (4-channel image + label map)
# run with: modal run torchio_test/modal_torchio_subject_test.py

import modal

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torchio", "torch", "numpy")
)

app = modal.App("277b-torchio-subject-test", image=image)

@app.function(gpu="T4")
def test_subject_augmentation():
    import torchio as tio
    import torch

    # simulate BraTS: 4 modalities stacked, plus a label map
    # shape matches what bratsdataloader.py returns after resize
    image_tensor = torch.randn(4, 128, 128, 128)
    label_tensor = torch.randint(0, 4, (1, 128, 128, 128)).float()

    subject = tio.Subject(
        image=tio.ScalarImage(tensor=image_tensor),
        label=tio.LabelMap(tensor=label_tensor),
    )
    print('before:', subject.image.shape, subject.label.shape)

    # spatial transforms apply to BOTH image and label
    spatial = tio.Compose([
        tio.RandomFlip(axes=('LR',)),
        tio.RandomAffine(scales=0.1),
    ])
    # intensity transforms apply ONLY to image never to label
    intensity = tio.Compose([
        tio.RandomNoise(std=0.05),
        tio.RandomBiasField(),
        tio.RandomGamma(log_gamma=0.3),
        tio.RescaleIntensity(out_min_max=(0, 1)),
    ], include=['image'])

    transforms = tio.Compose([spatial, intensity])
    result = transforms(subject)

    print('after image:', result.image.shape)
    print('after label:', result.label.shape)
    print('unique labels:', torch.unique(result.label.data))

    assert result.label.data.dtype in (torch.float32, torch.int64)
    return "ok"

@app.local_entrypoint()
def main():
    print(test_subject_augmentation.remote())