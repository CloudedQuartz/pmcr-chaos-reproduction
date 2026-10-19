"""Small OS8 encoder for correctness experiments, not the paper backbone."""

from torch import nn


class TinyEncoder(nn.Module):
    """Three stride-two convolutions; no pretrained weights or running statistics."""

    def __init__(self, channels=32):
        super().__init__()
        if isinstance(channels, bool) or not isinstance(channels, int) or channels < 1:
            raise ValueError("channels must be a positive integer")
        layers = []
        for input_channels in (3, channels, channels):
            layers.extend([
                nn.Conv2d(input_channels, channels, 3, stride=2, padding=1),
                nn.GroupNorm(1, channels),
                nn.ReLU(),
            ])
        self.layers = nn.Sequential(*layers)

    def forward(self, images):
        return self.layers(images)
