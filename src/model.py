"""Image classification model zoo and model-efficiency utilities."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import torch
from torch import nn
from torchvision.models import (
    MobileNet_V3_Small_Weights,
    ResNet18_Weights,
    mobilenet_v3_small,
    resnet18,
)


class ResidualBlock(nn.Module):
    """Two 3x3 convolutions with an optional projection shortcut."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        self.bn2 = nn.BatchNorm2d(out_channels)
        if stride != 1 or in_channels != out_channels:
            self.shortcut: nn.Module = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Apply the residual block."""
        output = self.relu(self.bn1(self.conv1(inputs)))
        output = self.bn2(self.conv2(output))
        return self.relu(output + self.shortcut(inputs))


class SEBlock(nn.Module):
    """Squeeze-and-Excitation channel attention with a bottleneck MLP."""

    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        if channels < 1 or reduction < 1:
            raise ValueError("SE channels and reduction must be positive.")
        hidden_channels = max(1, channels // reduction)
        self.squeeze = nn.AdaptiveAvgPool2d((1, 1))
        self.excitation = nn.Sequential(
            nn.Flatten(),
            nn.Linear(channels, hidden_channels),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_channels, channels),
            nn.Sigmoid(),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Return channel-wise reweighted features."""
        weights = self.excitation(self.squeeze(inputs)).unsqueeze(-1).unsqueeze(-1)
        return inputs * weights


class SEResidualBlock(ResidualBlock):
    """Residual block with channel attention immediately before the addition."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        reduction: int = 8,
    ) -> None:
        super().__init__(in_channels, out_channels, stride)
        self.se = SEBlock(out_channels, reduction=reduction)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Apply convolutions, squeeze-excitation, and the residual addition."""
        output = self.relu(self.bn1(self.conv1(inputs)))
        output = self.se(self.bn2(self.conv2(output)))
        return self.relu(output + self.shortcut(inputs))


class _PlainBlock(nn.Module):
    """Two Conv-BN-ReLU layers without a residual skip connection."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu1 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            bias=False,
        )
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu2 = nn.ReLU(inplace=True)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Apply both plain convolutional layers."""
        output = self.relu1(self.bn1(self.conv1(inputs)))
        return self.relu2(self.bn2(self.conv2(output)))


class _CNNFeatureMixin:
    """Shared feature-extraction helpers for the custom CNN family."""

    stem: nn.Sequential
    stage1: nn.Sequential
    stage2: nn.Sequential
    stage3: nn.Sequential
    head: nn.Sequential

    def _backbone_features(self, inputs: torch.Tensor) -> torch.Tensor:
        """Return the final spatial feature map."""
        features = self.stem(inputs)
        features = self.stage1(features)
        features = self.stage2(features)
        return self.stage3(features)

    def extract_features(self, inputs: torch.Tensor) -> torch.Tensor:
        """Return globally pooled features before dropout and classification."""
        features = self._backbone_features(inputs)
        return self.head[1](self.head[0](features))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Return class logits."""
        return self.head(self._backbone_features(inputs))

    def get_target_layer(self) -> nn.Module:
        """Return the final convolutional block for Grad-CAM."""
        return self.stage3[-1]


class CustomResCNN(_CNNFeatureMixin, nn.Module):
    """Six-block residual CNN with global average pooling for any input size."""

    def __init__(
        self,
        num_classes: int,
        in_channels: int = 3,
        base_channels: int = 32,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        _validate_model_args(num_classes, base_channels, dropout)
        self._build_layers(
            ResidualBlock, base_channels, in_channels, num_classes, dropout
        )

    def _build_layers(
        self,
        block_type: Callable[..., nn.Module],
        base_channels: int,
        in_channels: int,
        num_classes: int,
        dropout: float,
    ) -> None:
        """Create the shared stem, three stages, and classifier head."""
        # These module paths are intentionally preserved for old checkpoints.
        self.stem = nn.Sequential(
            nn.Conv2d(
                in_channels,
                base_channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),
        )
        self.stage1 = self._make_stage(block_type, base_channels, base_channels, 2, 1)
        self.stage2 = self._make_stage(
            block_type, base_channels, base_channels * 2, 2, 2
        )
        self.stage3 = self._make_stage(
            block_type, base_channels * 2, base_channels * 4, 2, 2
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(base_channels * 4, num_classes),
        )

    @staticmethod
    def _make_stage(
        block_type: Callable[..., nn.Module],
        in_channels: int,
        out_channels: int,
        blocks: int,
        stride: int,
    ) -> nn.Sequential:
        """Create a stage whose first block performs any required transition."""
        layers: list[nn.Module] = [
            block_type(in_channels, out_channels, stride=stride)
        ]
        layers.extend(
            block_type(out_channels, out_channels) for _ in range(blocks - 1)
        )
        return nn.Sequential(*layers)


class SimpleCNN(_CNNFeatureMixin, nn.Module):
    """Plain CNN ablation with the same depth and widths as CustomResCNN."""

    def __init__(
        self,
        num_classes: int,
        in_channels: int = 3,
        base_channels: int = 32,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        _validate_model_args(num_classes, base_channels, dropout)
        self._build_layers(
            _PlainBlock, base_channels, in_channels, num_classes, dropout
        )

    _build_layers = CustomResCNN._build_layers
    _make_stage = staticmethod(CustomResCNN._make_stage)


class SEResCNN(_CNNFeatureMixin, nn.Module):
    """Thesis model: CustomResCNN with squeeze-excitation in every block."""

    def __init__(
        self,
        num_classes: int,
        in_channels: int = 3,
        base_channels: int = 32,
        dropout: float = 0.2,
        se_reduction: int = 8,
    ) -> None:
        super().__init__()
        _validate_model_args(num_classes, base_channels, dropout)
        if se_reduction < 1:
            raise ValueError("se_reduction must be positive.")
        block_type = lambda in_c, out_c, stride=1: SEResidualBlock(
            in_c, out_c, stride=stride, reduction=se_reduction
        )
        self._build_layers(
            block_type, base_channels, in_channels, num_classes, dropout
        )

    _build_layers = CustomResCNN._build_layers
    _make_stage = staticmethod(CustomResCNN._make_stage)


class ResNet18Small(nn.Module):
    """Torchvision ResNet-18 adapted for 32x32-style images and from-scratch training."""

    def __init__(
        self,
        num_classes: int,
        in_channels: int = 3,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if num_classes < 1:
            raise ValueError("num_classes must be at least 1.")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in the range [0, 1).")
        self.resnet = resnet18(weights=None)
        self.resnet.conv1 = nn.Conv2d(
            in_channels, 64, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.resnet.maxpool = nn.Identity()
        feature_dim = self.resnet.fc.in_features
        self.resnet.fc = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(feature_dim, num_classes)
        )

    def _backbone_features(self, inputs: torch.Tensor) -> torch.Tensor:
        """Return the last spatial feature map from ResNet layer 4."""
        network = self.resnet
        features = network.conv1(inputs)
        features = network.bn1(features)
        features = network.relu(features)
        features = network.maxpool(features)
        features = network.layer1(features)
        features = network.layer2(features)
        features = network.layer3(features)
        return network.layer4(features)

    def extract_features(self, inputs: torch.Tensor) -> torch.Tensor:
        """Return pooled 512-dimensional features before dropout and classification."""
        features = self._backbone_features(inputs)
        return torch.flatten(self.resnet.avgpool(features), 1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Return class logits."""
        return self.resnet.fc(self.extract_features(inputs))

    def get_target_layer(self) -> nn.Module:
        """Return the final residual block for Grad-CAM."""
        return self.resnet.layer4[-1]


class MobileNetV3SmallClassifier(nn.Module):
    """MobileNetV3-Small transfer-learning wrapper for the Pokédex classifier."""

    def __init__(
        self,
        num_classes: int,
        dropout: float = 0.2,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        if num_classes < 1:
            raise ValueError("num_classes must be at least 1.")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in the range [0, 1).")
        weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        self.backbone = mobilenet_v3_small(weights=weights)
        feature_dim = self.backbone.classifier[-1].in_features
        self.backbone.classifier[2].p = dropout
        self.backbone.classifier[3] = nn.Linear(feature_dim, num_classes)

    def extract_features(self, inputs: torch.Tensor) -> torch.Tensor:
        """Return pooled 576-dimensional features before the classifier MLP."""
        features = self.backbone.features(inputs)
        features = self.backbone.avgpool(features)
        return torch.flatten(features, 1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Return class logits through the configured MobileNet classifier."""
        return self.backbone.classifier(self.extract_features(inputs))

    def get_target_layer(self) -> nn.Module:
        """Return the final feature block for Grad-CAM."""
        return self.backbone.features[-1]


class ResNet18PretrainedClassifier(nn.Module):
    """Standard-stem ResNet-18 wrapper for ImageNet-scale transfer learning."""

    def __init__(
        self,
        num_classes: int,
        dropout: float = 0.2,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        if num_classes < 1:
            raise ValueError("num_classes must be at least 1.")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in the range [0, 1).")
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        self.backbone = resnet18(weights=weights)
        feature_dim = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(feature_dim, num_classes)
        )

    def extract_features(self, inputs: torch.Tensor) -> torch.Tensor:
        """Return pooled 512-dimensional features before dropout and classification."""
        network = self.backbone
        features = network.conv1(inputs)
        features = network.bn1(features)
        features = network.relu(features)
        features = network.maxpool(features)
        features = network.layer1(features)
        features = network.layer2(features)
        features = network.layer3(features)
        features = network.layer4(features)
        features = network.avgpool(features)
        return torch.flatten(features, 1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Return class logits from the wrapped ResNet trainable head."""
        return self.backbone.fc(self.extract_features(inputs))

    def get_target_layer(self) -> nn.Module:
        """Return the final residual block for Grad-CAM."""
        return self.backbone.layer4[-1]


def _validate_model_args(num_classes: int, base_channels: int, dropout: float) -> None:
    """Validate settings shared by the custom CNN models."""
    if num_classes < 1:
        raise ValueError("num_classes must be at least 1.")
    if base_channels < 1:
        raise ValueError("base_channels must be positive.")
    if not 0.0 <= dropout < 1.0:
        raise ValueError("dropout must be in the range [0, 1).")


def build_model(config: dict[str, Any], num_classes: int) -> nn.Module:
    """Construct the model selected by model.name, defaulting to the legacy model."""
    model_config = config.get("model", config)
    name = str(model_config.get("name", "res_cnn")).lower()
    in_channels = int(model_config.get("in_channels", 3))
    base_channels = int(model_config.get("base_channels", 32))
    dropout = float(model_config.get("dropout", 0.2))

    if name == "simple_cnn":
        return SimpleCNN(num_classes, in_channels, base_channels, dropout)
    if name == "res_cnn":
        return CustomResCNN(num_classes, in_channels, base_channels, dropout)
    if name == "se_res_cnn":
        return SEResCNN(
            num_classes,
            in_channels,
            base_channels,
            dropout,
            se_reduction=int(model_config.get("se_reduction", 8)),
        )
    if name == "resnet18_small":
        return ResNet18Small(num_classes, in_channels, dropout)
    if name == "mobilenet_v3_small":
        return MobileNetV3SmallClassifier(
            num_classes,
            dropout=dropout,
            pretrained=bool(model_config.get("pretrained", True)),
        )
    if name == "resnet18_pretrained":
        return ResNet18PretrainedClassifier(
            num_classes,
            dropout=dropout,
            pretrained=bool(model_config.get("pretrained", True)),
        )
    supported = (
        "simple_cnn, res_cnn, se_res_cnn, resnet18_small, "
        "mobilenet_v3_small, resnet18_pretrained"
    )
    raise ValueError(f"Unsupported model.name {name!r}; choose one of: {supported}.")


def count_parameters(model: nn.Module) -> int:
    """Count trainable model parameters."""
    return sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )


def measure_model_efficiency(
    model: nn.Module,
    image_size: int,
    device: torch.device | str,
    in_channels: int = 3,
    runs: int = 20,
) -> dict[str, int | float]:
    """Measure parameter count, state size, and mean batch-1 inference latency."""
    if image_size < 1 or in_channels < 1 or runs < 1:
        raise ValueError("image_size, in_channels, and runs must be positive.")
    if device == "auto":
        from .utils import get_device

        resolved_device = get_device("auto")
    else:
        resolved_device = torch.device(device)

    model_size_bytes = sum(
        tensor.numel() * tensor.element_size()
        for tensor in model.state_dict().values()
    )
    model.to(resolved_device)
    was_training = model.training
    model.eval()
    sample = torch.randn(
        1, in_channels, image_size, image_size, device=resolved_device
    )

    def synchronize() -> None:
        if resolved_device.type == "cuda":
            torch.cuda.synchronize(resolved_device)
        elif resolved_device.type == "mps":
            torch.mps.synchronize()

    try:
        with torch.inference_mode():
            for _ in range(min(3, runs)):
                model(sample)
            synchronize()
            start = time.perf_counter()
            for _ in range(runs):
                model(sample)
            synchronize()
            latency_ms = (time.perf_counter() - start) * 1000.0 / runs
    finally:
        model.train(was_training)

    return {
        "params": count_parameters(model),
        "model_size_mb": model_size_bytes / (1024.0 * 1024.0),
        "latency_ms": float(latency_ms),
    }
