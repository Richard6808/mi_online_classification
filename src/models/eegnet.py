
import torch
import torch.nn as nn


class EEGNet(nn.Module):
    """
    EEGNet for 4-class motor imagery EEG classification.

    Input:
        (B, 1, C, T) or (B, C, T)

    Output:
        (B, n_classes)
    """

    def __init__(
        self,
        n_channels=22,
        n_times=1000,
        n_classes=4,
        F1=8,
        D=2,
        F2=16,
        temporal_kernel=64,
        dropout=0.5,
    ):
        super().__init__()

        if F2 != F1 * D:
            raise ValueError("F2 应等于 F1 * D")

        self.n_channels = n_channels
        self.n_times = n_times

        # Block 1: Temporal convolution
        self.temporal_conv = nn.Sequential(
            nn.Conv2d(
                1,
                F1,
                kernel_size=(1, temporal_kernel),
                padding="same",
                bias=False,
            ),
            nn.BatchNorm2d(F1),
        )

        # Block 1: Depthwise spatial convolution
        self.spatial_conv = nn.Sequential(
            nn.Conv2d(
                F1,
                F1 * D,
                kernel_size=(n_channels, 1),
                groups=F1,
                bias=False,
            ),
            nn.BatchNorm2d(F1 * D),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, 4)),
            nn.Dropout(dropout),
        )

        # Block 2: Depthwise temporal convolution
        self.depthwise_temporal = nn.Conv2d(
            F2,
            F2,
            kernel_size=(1, 16),
            padding="same",
            groups=F2,
            bias=False,
        )

        # Block 2: Pointwise convolution
        self.pointwise_conv = nn.Sequential(
            nn.Conv2d(F2, F2, kernel_size=(1, 1), bias=False),
            nn.BatchNorm2d(F2),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, 8)),
            nn.Dropout(dropout),
        )

        self.classifier = nn.Linear(
            F2 * (n_times // 4 // 8),
            n_classes,
        )

    def forward_features(self, x):
        # Allow (B, C, T) input
        if x.ndim == 3:
            x = x.unsqueeze(1)

        if x.ndim != 4:
            raise ValueError(
                f"输入必须为 3 或 4 维，实际为 {x.shape}"
            )

        if x.shape[1] != 1 or x.shape[2] != self.n_channels:
            raise ValueError(
                f"期望输入形状 (B, 1, {self.n_channels}, T)，"
                f"实际为 {tuple(x.shape)}"
            )

        if x.shape[-1] != self.n_times:
            raise ValueError(
                f"期望时间长度 {self.n_times}，"
                f"实际为 {x.shape[-1]}"
            )

        x = self.temporal_conv(x)
        x = self.spatial_conv(x)
        x = self.depthwise_temporal(x)
        x = self.pointwise_conv(x)

        x = torch.flatten(x, start_dim=1)
        return x

    def forward(self, x, return_features=False):
        features = self.forward_features(x)
        logits = self.classifier(features)
        if return_features:
            return logits, features
        return logits
