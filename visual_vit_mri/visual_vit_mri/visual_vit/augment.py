"""GPU-side normalisation, augmentation and the corruption (robustness) benchmark."""
import math
import torch
import torch.nn.functional as F


def znorm(x):
    """Per-image z-score: removes global scanner intensity scale/offset."""
    return (x - x.mean((1, 2, 3), keepdim=True)) / (x.std((1, 2, 3), keepdim=True) + 1e-6)


def gpu_augment(x):
    """x in [0,1], shape (B,1,S,S). Horizontal flip + small affine + gamma/contrast.
    Deliberately no vertical flip and no elastic deformation (anatomy-preserving)."""
    B, dev = x.size(0), x.device
    ang = (torch.rand(B, device=dev) * 2 - 1) * math.radians(15)
    sc = 1 + (torch.rand(B, device=dev) * 2 - 1) * 0.10
    tx, ty = (torch.rand(2, B, device=dev) * 2 - 1) * 0.08
    fl = (torch.rand(B, device=dev) < 0.5).float() * 2 - 1
    c, s = torch.cos(ang) / sc, torch.sin(ang) / sc
    theta = torch.stack([torch.stack([c * fl, -s, tx], 1), torch.stack([s * fl, c, ty], 1)], 1)
    x = F.grid_sample(x, F.affine_grid(theta, x.shape, align_corners=False), padding_mode="zeros", align_corners=False)
    x = x.clamp(0, 1) ** torch.exp((torch.rand(B, 1, 1, 1, device=dev) * 2 - 1) * 0.25)
    return (x * (1 + (torch.rand(B, 1, 1, 1, device=dev) * 2 - 1) * 0.15)).clamp(0, 1)


def _gblur(x, sig):
    k = int(2 * math.ceil(3 * sig) + 1)
    ax = torch.arange(k, device=x.device) - k // 2
    g = torch.exp(-ax.float() ** 2 / (2 * sig ** 2)); g = g / g.sum()
    x = F.conv2d(F.pad(x, (k // 2, k // 2, 0, 0), mode="reflect"), g.view(1, 1, 1, k))
    return F.conv2d(F.pad(x, (0, 0, k // 2, k // 2), mode="reflect"), g.view(1, 1, k, 1))


def _bias(x):
    S = x.shape[-1]; l = torch.linspace(-1, 1, S, device=x.device)
    return (x * (1 + 0.4 * (0.7 * l[None, :] + 0.3 * l[:, None]))).clamp(0, 1)


def _rot(x, deg):
    a = math.radians(deg)
    th = torch.tensor([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0]], device=x.device).float()
    return F.grid_sample(x, F.affine_grid(th[None].repeat(len(x), 1, 1), x.shape, align_corners=False), align_corners=False)


# Applied to test images in [0,1] BEFORE znorm.
CORRUPTIONS = {
    "gauss_0.10": lambda x: (x + 0.10 * torch.randn_like(x)).clamp(0, 1),
    "rician_0.08": lambda x: torch.sqrt((x + 0.08 * torch.randn_like(x)) ** 2 + (0.08 * torch.randn_like(x)) ** 2).clamp(0, 1),
    "blur_s2": lambda x: _gblur(x, 2.0),
    "gamma_0.6": lambda x: x.clamp(0, 1) ** 0.6,
    "gamma_1.6": lambda x: x.clamp(0, 1) ** 1.6,
    "lowcontrast": lambda x: (0.5 + 0.6 * (x - 0.5)).clamp(0, 1),
    "bias_field": _bias,
    "lowres_x2": lambda x: F.interpolate(F.interpolate(x, scale_factor=0.5, mode="bilinear"), size=x.shape[-2:], mode="bilinear"),
    "rot_20": lambda x: _rot(x, 20),
}
