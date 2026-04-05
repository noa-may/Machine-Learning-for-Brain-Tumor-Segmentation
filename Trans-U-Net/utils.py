# pre-defined functions and variables
import torch
import torch.nn as nn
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


#CONFIGS = {'ViT-B_16': configs.get_b16_config()}