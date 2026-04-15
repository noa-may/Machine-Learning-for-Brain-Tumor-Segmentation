# modal_torchio_test.py
# tests torchio augmentation on our brain mri data
# run with: modal run modal_torchio_test.py
# pip install modal torchio

import modal

# set up the environment with everything we need
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torchio",
        "torch",
        "numpy",
    )
)

app = modal.App("277b-torchio-augmentation", image=image)

@app.function(gpu="T4")
def test_augmentation():
    import torchio as tio
    import torch
    
    # simulate our 128x128x128 preprocessed data like ms007jackson mentioned
    # shape is (1, 128, 128, 128) - 1 channel, h, w, d
    tensor = torch.randn(1, 128, 128, 128)
    image = tio.ScalarImage(tensor=tensor)
    subject = tio.Subject(t1=image)
    print('initial shape: ', subject.t1.shape)
    
    # augmentation pipeline for brain mri
    # these are the transforms worth looking at for training
    transforms = tio.Compose([
        tio.RandomFlip(axes=('LR',)),          # flip left right - common for brain
        tio.RandomAffine(scales=0.1),           # small scaling
        tio.RandomNoise(std=0.05),              # add noise
        tio.RandomBiasField(),                  # mri artifact simulation
        tio.RandomGamma(log_gamma=0.3),         # intensity variation
        tio.RescaleIntensity(out_min_max=(0, 1)), # normalize to 0-1
    ])
    
    result = transforms(subject)
    print('after augmentation: ', result.t1.shape)
    
    # check tensor is on gpu
    x = result.t1.data.cuda()
    print('device: ', x.device)
    print('dtype: ', x.dtype)
    
    return str(result.t1.shape)

@app.local_entrypoint()
def main():
    print('running torchio augmentation test on modal gpu...')
    result = test_augmentation.remote()
    print('final shape: ', result)