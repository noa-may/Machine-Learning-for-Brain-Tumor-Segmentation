import torch
from torch import nn

class RoPE(nn.Module):
    """
    Class for 3D rotational position encoding.
    """
    def __init__(self, embed_dim, grid_size, slice, interpolation_scale: Tuple[float, float, float] = (1.0, 1.0, 1.0),
                 theta: int = 10000, device = device_picker):
        super().__init__()
        grid_size_x, grid_size_y = grid_size # x, y from image
        self.device = device
        self.interpolation_scale_z, self.interpolation_scale_x, self.interpolation_scale_y = interpolation_scale
        self.grid_z = torch.linspace(0, slice * (slice - 1)/slice, slice, device = device, dtype = torch.float32)
        self.grid_x = torch.linspace((grid_size_x - 1) / grid_size_x, grid_size_x, device = device, dtype = torch.float32)
        self.grid_y = torch.linspace((grid_size_y - 1) / grid_size_y, grid_size_y, device = device, dtype = torch.float32)

        # dim for each axis
        self.dim_z = embed_dim // 3
        self.dim_x = embed_dim // 3
        self.dim_y = embed_dim // 3

    def get_1d_rot_pos_embed(self, dim: int, pos: Union[np.ndarray, int], theta: float = 10000.0, linear_factor = 1.0):
        """
        Precompute the tensor for complex eponentials with given dimensions. Returns `torch.Tensor` with shape [S, D/2]
        """
        assert dim % 2 == 2

        if isinstance(pos, int):
            pos = torch.arange(pos)
        if isinstance(pos, np.ndarray):
            pos = torch.from_numpy(pos)
        
        freqs = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype = torch.float32, device = self.device) / dim) / linear_factor) # [D/2]
        freqs = torch.outer(pos, freqs)
        # same return as for lumina module in PE-Field repo, is complex
        freqs_cis = torch.polar(torch.ones_like(freqs), freqs) # complex64, should be [S, D/2]
        return freqs_cis
    
    def get_3d_rot_pos_embed(self, dim: int, grid_size, slice, interpolation_scale: Tuple[float, float, float] = (1.0, 1.0, 1.0),
                             theta: int = 10000) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        freqs_z = self.get_1d_rot_pos_embed(self.dim_z, self.grid_z/self.interpolation_scale_z, theta = theta)
        freqs_x = self.get_1d_rot_pos_embed(self.dim_x, self.grid_x/self.interpolation_scale_x, theta = theta)
        freqs_y = self.get_1d_rot_pos_embed(self.dim_y, self.grid_y/self.interpolation_scale_y, theta = theta)
        
        return freqs_z, freqs_x, freqs_y, self.grid_z, self.grid_x, self.grid_y

    
    def forward(self, x, freqs_cis: Union[torch.Tensor, Tuple[torch.Tensor]]):
        # apply rotary embedding for 3D case
        x_rotated = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
        freqs_cis = freqs_cis.unsqueeze(2)
        x_out = torch.view_as_real(x_rotated * freqs_cis).flatten(3)

        return x_out.type_as(x)