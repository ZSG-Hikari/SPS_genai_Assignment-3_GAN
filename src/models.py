import torch
import torch.nn as nn
import torch.nn.functional as F

def weights_init_dcgan(m):
    cname = m.__class__.__name__
    if "Conv" in cname or "Linear" in cname:
        nn.init.normal_(m.weight, 0.0, 0.02)
        if getattr(m, "bias", None) is not None:
            nn.init.zeros_(m.bias)
    elif "BatchNorm" in cname:
        nn.init.normal_(m.weight, 1.0, 0.02)
        nn.init.zeros_(m.bias)

class Generator(nn.Module):
    def __init__(self, nz: int = 100):
        super().__init__()
        self.fc = nn.Linear(nz, 7 * 7 * 128)
        self.deconv1 = nn.ConvTranspose2d(128, 64, 4, 2, 1)
        self.bn1 = nn.BatchNorm2d(64)
        self.deconv2 = nn.ConvTranspose2d(64, 1, 4, 2, 1)

    def forward(self, z):
        x = self.fc(z).view(-1, 128, 7, 7)
        x = F.relu(self.bn1(self.deconv1(x)), inplace=True)
        x = torch.tanh(self.deconv2(x))
        return x

class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 64, 4, 2, 1)
        self.conv2 = nn.Conv2d(64, 128, 4, 2, 1)
        self.bn2 = nn.BatchNorm2d(128)
        self.fc = nn.Linear(128 * 7 * 7, 1)
        self.lrelu = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        x = self.lrelu(self.conv1(x))
        x = self.lrelu(self.bn2(self.conv2(x)))
        x = x.view(x.size(0), -1)
        return self.fc(x).squeeze(1)

    @torch.no_grad()
    def prob(self, x):
        return torch.sigmoid(self.forward(x))
