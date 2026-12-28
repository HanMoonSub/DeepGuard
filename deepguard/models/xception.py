import timm
import torch
from torch import nn

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class XceptionDetector(nn.Module):
    """Public Xception baseline: timm legacy_xception backbone and a linear head.

    Inputs arrive ImageNet-normalized and are converted to the mean 0.5 / std 0.5
    range the pretrained weights expect.
    """

    def __init__(self, pretrained: bool = True):
        super().__init__()
        self.feat_extractor = timm.create_model(
            "legacy_xception.tf_in1k", pretrained=pretrained, num_classes=0
        )
        self.head = nn.Linear(2048, 1)  # default PyTorch initialization, no dropout
        for name, values in (("mean", IMAGENET_MEAN), ("std", IMAGENET_STD)):
            tensor = torch.tensor(values).view(1, 3, 1, 1)
            self.register_buffer(name, tensor, persistent=False)

    def no_weight_decay_keywords(self):
        # BatchNorm layers inside the blocks are named like "rep.1", so they are
        # found by type. Biases are already excluded by the optimizer builder.
        return {
            f"{module_name}.{param_name}"
            for module_name, module in self.named_modules()
            if isinstance(module, nn.BatchNorm2d)
            for param_name, _ in module.named_parameters(recurse=False)
        }

    def forward(self, x):
        x = (x * self.std + self.mean - 0.5) / 0.5
        return self.head(self.feat_extractor(x))
