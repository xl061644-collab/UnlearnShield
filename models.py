"""ResNet18 architecture for CIFAR-10 and functional parameter wrapper."""

from collections import OrderedDict
from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision


class ResNet(torchvision.models.ResNet):
    """CIFAR-10 ResNet adaptation (3x3 stem conv, stride=1, no maxpool)."""

    def __init__(
        self,
        block,
        layers,
        num_classes=10,
        groups=1,
        base_width=64,
        replace_stride_with_dilation=None,
        norm_layer=None,
        strides=(1, 2, 2, 2),
        pool="avg",
    ):
        super(torchvision.models.ResNet, self).__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        self._norm_layer = norm_layer

        self.dilation = 1
        if replace_stride_with_dilation is None:
            replace_stride_with_dilation = [False, False, False, False]
        self.groups = groups

        self.inplanes = base_width
        self.base_width = 64
        self.conv1 = nn.Conv2d(3, self.inplanes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = norm_layer(self.inplanes)
        self.relu = nn.ReLU(inplace=True)

        self.layers = nn.ModuleList()
        width = self.inplanes
        for idx, layer in enumerate(layers):
            self.layers.append(
                self._make_layer(
                    block,
                    width,
                    layer,
                    stride=strides[idx],
                    dilate=replace_stride_with_dilation[idx],
                )
            )
            width *= 2

        self.pool = nn.AdaptiveAvgPool2d((1, 1)) if pool == "avg" else nn.AdaptiveMaxPool2d((1, 1))
        self.fc = nn.Linear(width // 2 * block.expansion, num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _forward_impl(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        for layer in self.layers:
            x = layer(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x


def build_resnet18(num_classes=10):
    """Build CIFAR-10 ResNet18."""
    return ResNet(
        torchvision.models.resnet.BasicBlock,
        [2, 2, 2, 2],
        num_classes=num_classes,
        base_width=64,
    )


class MetaMonkey(nn.Module):
    """Functional wrapper enabling differentiable forward passes with custom parameter dicts."""

    def __init__(self, net):
        super().__init__()
        self.net = net
        self.nparameters = OrderedDict(net.named_parameters())

    def forward(self, inputs, parameters=None):
        if parameters is None:
            return self.net(inputs)

        param_gen = iter(parameters.values())
        method_pile = []

        for _, module in self.net.named_modules():
            if isinstance(module, nn.Conv2d):
                ext_weight = next(param_gen)
                ext_bias = next(param_gen) if module.bias is not None else None
                method_pile.append(module.forward)
                module.forward = partial(
                    F.conv2d,
                    weight=ext_weight,
                    bias=ext_bias,
                    stride=module.stride,
                    padding=module.padding,
                    dilation=module.dilation,
                    groups=module.groups,
                )
            elif isinstance(module, nn.BatchNorm2d):
                exp_avg = 0.0 if module.momentum is None else module.momentum
                if module.training and module.track_running_stats:
                    if module.num_batches_tracked is not None:
                        module.num_batches_tracked += 1
                        if module.momentum is None:
                            exp_avg = 1.0 / float(module.num_batches_tracked)
                ext_weight = next(param_gen)
                ext_bias = next(param_gen)
                method_pile.append(module.forward)
                module.forward = partial(
                    F.batch_norm,
                    running_mean=module.running_mean,
                    running_var=module.running_var,
                    weight=ext_weight,
                    bias=ext_bias,
                    training=module.training or not module.track_running_stats,
                    momentum=exp_avg,
                    eps=module.eps,
                )
            elif isinstance(module, nn.Linear):
                lin_weights = next(param_gen)
                lin_bias = next(param_gen)
                method_pile.append(module.forward)
                module.forward = partial(F.linear, weight=lin_weights, bias=lin_bias)

        try:
            output = self.net(inputs)
        finally:
            for _, module in self.net.named_modules():
                if isinstance(module, (nn.Conv2d, nn.BatchNorm2d, nn.Linear)):
                    module.forward = method_pile.pop(0)

        return output
