import torch


def dot(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return torch.sum(x * y, -1, keepdim=True)


def reflect(x: torch.Tensor, n: torch.Tensor) -> torch.Tensor:
    return 2 * dot(x, n) * n - x


def length(x: torch.Tensor, eps: float = 1e-20) -> torch.Tensor:
    return torch.sqrt(torch.clamp(dot(x, x), min=eps))  # Clamp to avoid nan gradients because grad(sqrt(0)) = NaN


def safe_normalize(x: torch.Tensor, eps: float = 1e-20) -> torch.Tensor:
    return x / length(x, eps)


def linear2srgb(tensor_0to1):
    srgb_linear_thres = 0.0031308
    srgb_linear_coeff = 12.92
    srgb_exponential_coeff = 1.055
    srgb_exponent = 2.4

    tensor_0to1 = torch.clamp(tensor_0to1, min=1e-10, max=1.0)

    tensor_linear = tensor_0to1 * srgb_linear_coeff
    tensor_nonlinear = srgb_exponential_coeff * (torch.pow(tensor_0to1, 1 / srgb_exponent)) - (srgb_exponential_coeff - 1)

    is_linear = tensor_0to1 <= srgb_linear_thres
    tensor_srgb = torch.where(is_linear, tensor_linear, tensor_nonlinear)
    return tensor_srgb


def linear2srgb_loss(tensor):
    """
    sRGB encoding for losses: the standard curve on [0.0031308, 1], extended linearly outside it so the gradient never
    vanishes. Below the threshold the curve is already linear (slope 12.92, also used for negative values); above 1 it
    continues with its slope at 1 (1.055 / 2.4), so a render brighter than white is still pulled back toward the target.
    The power is evaluated on a clamped copy: torch.where would otherwise route NaN gradients from the unused branch.
    """
    threshold, slope_at_one = 0.0031308, 1.055 / 2.4
    curved = 1.055 * torch.pow(tensor.clamp(threshold, 1.0), 1 / 2.4) - 0.055
    return torch.where(tensor <= threshold, tensor * 12.92, torch.where(tensor > 1.0, 1.0 + (tensor - 1.0) * slope_at_one, curved))


def srgb2linear(tensor_0to1):
    srgb_linear_thres = 0.04045
    srgb_linear_coeff = 12.92
    srgb_exponential_coeff = 1.055
    srgb_exponent = 2.4

    tensor_0to1 = torch.clamp(tensor_0to1, min=1e-10, max=1.0)

    tensor_linear = tensor_0to1 / srgb_linear_coeff
    tensor_nonlinear = torch.pow((tensor_0to1 + srgb_exponential_coeff - 1) / srgb_exponential_coeff, srgb_exponent)

    is_linear = tensor_0to1 <= srgb_linear_thres
    tensor_srgb = torch.where(is_linear, tensor_linear, tensor_nonlinear)
    return tensor_srgb
