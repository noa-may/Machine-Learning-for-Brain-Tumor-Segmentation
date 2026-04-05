# pre-defined functions and variables
import torch
import torch.nn as nn
from resize_right import resize
import interp_methods
#from . import vit_configs as configs


swish =  lambda x: x * torch.sigmoid(x)
activation_fns = {"gelu": torch.nn.functional.gelu, "relu": torch.nn.functional.relu, "swish" : swish}

def np2th(weights, conv = False):
    """Possibly convert HWIO to OIHW"""
    if conv:
        weights = weights.tranpose([3, 2, 0, 1])
    return torch.from_numpy(weights)


class LayerScale(nn.Module):
    def __init__(self, dim, init_values = 1e-5, inplace = False):
        super().__init__()
        self.inplace = inplace
        self.gamma = nn.Parameter(init_values * torch.ones(dim))

    def forward(self, x):
        return x.mul_(self.gamma) if self.inplace else x * self.gamma


class Upsample(nn.Module): # will want to modify this, likely
    def __init__(self, size = None, scale_factor = None, mode = 'trilinear', align_corners = False):
        super(Upsample, self).__init__()

        self.align_corners = align_corners
        self.mode = mode
        self.scale_factor = scale_factor
        self.size = size

    def forward(self, x):
        return nn.functional.interpolate(x, size = self.size, scale_factor = self.scale_factor, mode = self.mode,
        align_corners = self.align_corners)

class ImageDownsample():
    """Class made for downsampling 5D tensors from 3D image data to be able to run on local computers"""
    def __init__(self, img_data, max_hwd = (64, 64, 64), is_numpy = True):
        if is_numpy:
            n, h, w, d = img_data.shape
        else:
            n, h, w, d = img_data.size()
        assert (h, w, d) > max_hwd, "Are you sure you want to downsample? Check the dimensions again!"
        self.scale_factors = (1, max_hwd[0]/h, max_hwd[1]/w, max_hwd[2]/d)
    
    def __call__(self, x: torch.Tensor):
        new_x = resize(x, scale_factors=self.scale_factors, out_shape=None,
                    interp_method=interp_methods.lanczos2, support_sz=None,
                    antialiasing=True, by_convs=False, scale_tolerance=0.1,
                    max_numerator=10, pad_mode='constant')
        return new_x 

#CONFIGS = {'ViT-B_16': configs.get_b16_config()}