import torch
import torch.nn.functional as F

def vgg_maxpool(x: torch.Tensor) -> torch.Tensor:
    channels_first = x.permute(0,3,1,2)
    pooled =F.max_pool2d(channels_first , kernel_size = 2,stride = 2)
    return pooled.permute(0,2,3,1)
