import torch.nn as nn


def blok(i, o):
    return nn.Sequential(
        nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
        nn.MaxPool2d(2))


class TumorCNN(nn.Module):
    def __init__(self, n_class=4):
        super().__init__()
        self.features = nn.Sequential(blok(3, 32), blok(32, 64), blok(64, 128), blok(128, 256))
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Dropout(0.4), nn.Linear(256, n_class))

    def forward(self, x):
        return self.head(self.features(x))
