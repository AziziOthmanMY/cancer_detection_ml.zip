import torch, torch.nn as nn

class DoubleConv(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, 3, padding=1), nn.ReLU(inplace=True)
        )
    def forward(self,x): return self.net(x)

class UNet(nn.Module):
    def __init__(self, in_channels=3, out_classes=1):
        super().__init__()
        self.dconv_down1 = DoubleConv(in_channels, 64)
        self.pool = nn.MaxPool2d(2)
        self.dconv_down2 = DoubleConv(64, 128)
        self.up_trans1 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.conv_last = nn.Conv2d(64, out_classes, 1)

    def forward(self, x):
        c1 = self.dconv_down1(x)
        p1 = self.pool(c1)
        c2 = self.dconv_down2(p1)
        up1 = self.up_trans1(c2)
        x = torch.cat([up1, c1], dim=1) if up1.shape==c1.shape else up1
        out = self.conv_last(x)
        return out
