import torch

def vgg_conv_block(x: torch.Tensor, kernels: list,
                   biases: list) -> torch.Tensor:
    """
    Returns the block activations with shape (B, H, W, C_out) and the dtype of x.
    """
    output = x.permute(0, 3, 1, 2)
    for kernel, bias in zip(kernels, biases):
        weight = kernel.permute(3, 2, 0, 1)
        padding = kernel.shape[0] // 2
        output = torch.relu(torch.nn.functional.conv2d(output, weight, bias, padding=padding))
    return output.permute(0, 2, 3, 1)