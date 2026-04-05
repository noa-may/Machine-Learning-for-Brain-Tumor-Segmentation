import nibabel as nib
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, utils

import os, glob
import pathlib

import numpy as np
import matplotlib.pyplot as plt


class MyCustomDataset(Dataset):
    """ Using very small dataset with whatever is in `sample_img` directory. A container. """
    def __init__(self, img_dir = os.getcwd()+'/sample_imgs', transform = None):
        """
        Arguments:
        img_dir: path to sample_imgs folder, will need to adjust depending on current working directory;
            only works with .nii files for now
        ***TO ADD: some file with labels... dataframe?
        ***NEED TO ADD LABELED DATA
        """
        self.labels = None
        self.img_dir = img_dir
        self.transform = transform
        self._img_path_list = list(pathlib.Path(img_dir).glob('*.nii'))
        self._img_path_list = list(map(lambda x: str(x), self._img_path_list)) # convert to str
        self._IXI_nums = {}
        #self._img_list = list(map(lambda x: nib.load(str(x)).get_fdata(), img_path_list))
        for i, file in enumerate(self._img_path_list):
            parts = file.split('-')
            IXI_parts = parts[0].split('IXI')
            ixi_part = IXI_parts[1]
            num = ixi_part.lstrip('0')
            self._IXI_nums[int(num)] = i
        
    
    def __len__(self):
        """
        Returns number of ".nii" files at the designated img_dir (image directory)
        """
        return len(self._img_path_list)
    
    def __getitem__(self, idx, IXI_index = False):
        """
        Get nii image given either true index or IXI index.
        """
        if IXI_index and idx in self._IXI_nums:
            path = self._img_path_list[self._IXI_nums[idx]]
        elif not IXI_index:
            path = self._img_path_list[idx]
        else:
            raise IndexError('Index is out of bounds, check IXI_index and idx values!')
        img = nib.load(path).get_fdata() # should be ndarray
        data = torch.from_numpy(img)
        return data
        
    
            
