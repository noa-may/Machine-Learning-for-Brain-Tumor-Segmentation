# this is a test
# run this to make sure torchio is working before you start coding
# python3 -m pytest torchio_test/tests/test_torchio.py -v

import torchio as tio
import torch

# just makes a fake 3d mri image so we dont have to download anything
def make_subject():
    tensor = torch.randn(1, 64, 64, 64)
    image = tio.ScalarImage(tensor=tensor)
    subject = tio.Subject(t1=image)
    return subject

# make sure torchio installed correctly
def test_import():
    print('torchio version: ', tio.__version__)
    assert tio.__version__ is not None

# make sure we can create a subject
def test_load_image():
    subject = make_subject()
    print('t1 shape: ', subject.t1.shape)
    assert subject is not None

# flip the image - shape shouldnt change
def test_flip():
    subject = make_subject()
    shape_before = subject.t1.shape
    flip = tio.RandomFlip()
    result = flip(subject)
    print('before: ', shape_before)
    print('after: ', result.t1.shape)
    assert result.t1.shape == shape_before

# add noise - shape shouldnt change either
def test_noise():
    subject = make_subject()
    noise = tio.RandomNoise()
    result = noise(subject)
    print('after noise: ', result.t1.shape)
    assert result.t1.shape == subject.t1.shape

# chain transforms together like we do in training
def test_compose():
    subject = make_subject()
    transforms = tio.Compose([
        tio.RandomFlip(),
        tio.RandomNoise(),
        tio.RescaleIntensity(out_min_max=(0, 1)),
    ])
    result = transforms(subject)
    print('after transforms: ', result.t1.shape)
    assert result is not None

# check output is actually a torch tensor - needed for the dataloader
def test_to_tensor():
    subject = make_subject()
    x = subject.t1.data
    print('tensor shape: ', x.shape)
    assert isinstance(x, torch.Tensor)
    