import torch.nn as nn
import torch

class FractalBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()

        self.p1 = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch), #added
            nn.ReLU()
        )

        self.p2 = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch), #added
            nn.ReLU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch), #added
            nn.ReLU()
        )

        self.p3 = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch), #added
            nn.ReLU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch), #added
            nn.ReLU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch), #added
            nn.ReLU()
        )

        self.fuse = nn.Conv2d(out_ch * 3, out_ch, kernel_size=1)

    def forward(self, x):
        a = self.p1(x)
        b = self.p2(x)
        c = self.p3(x)
        x = torch.cat([a, b, c], dim=1) #this is the characteristic of fractal-u-net. we are concatinating our shallow and deep paths within each conv block
        x = self.fuse(x)
        return x


class FractalUNet(nn.Module):
    def __init__(self):
        super().__init__()

        self.enc1 = FractalBlock(4, 16) #instead of basic conv, replace with fractal block
        self.pool1 = nn.MaxPool2d(2)

        self.enc2 = FractalBlock(16, 32)
        self.pool2 = nn.MaxPool2d(2)

        self.bottleneck = FractalBlock(32, 64)

        self.up2 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.dec2 = FractalBlock(64, 32)

        self.up1 = nn.ConvTranspose2d(32, 16, 2, stride=2)
        self.dec1 = FractalBlock(32, 16)

        self.out = nn.Conv2d(16, 1, kernel_size=1)

    def forward(self, x):
        e1 = self.enc1(x)
        p1 = self.pool1(e1)

        e2 = self.enc2(p1)
        p2 = self.pool2(e2)

        b = self.bottleneck(p2)

        u2 = self.up2(b)
        u2 = torch.cat([u2, e2], dim=1)
        d2 = self.dec2(u2)

        u1 = self.up1(d2)
        u1 = torch.cat([u1, e1], dim=1)
        d1 = self.dec1(u1)

        return self.out(d1)
