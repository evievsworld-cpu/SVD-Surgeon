"""
Symmetries of a low-rank factorization, for Experiment I (supervisor's question 2).

Each compressed linear layer of the SVD-LLM fork is a pair
    <name>_v_proj.weight = B   (r x in)    applied first
    <name>_u_proj.weight = A   (out x r)   applied second, has the bias
so the layer computes A (B x) + bias, with W = A B. For any invertible r x r
matrix M, (A M)(M^-1 B) = W, so the FP32 model is unchanged, but the quantized
model can change. RTN and GPTQ quantize each row of a weight on its own min-max
grid (per output channel).

Transforms, applied in this order when combined:
  scale a     A <- a A,  B <- B / a.  Expected to change nothing: Q(aA) = a Q(A)
              and Q(B/a) = Q(B)/a for per-row grids; GPTQ's Hessian and its 1%
              damping scale the same way.
  beta        move the singular values between the factors. SVD-LLM and Surgeon
              store A = U Sigma^(1/2) with orthonormal U (checked: off-diagonal
              of A^T A is 4e-7 of its diagonal), so sigma_k is the squared norm
              of column k of A. beta gives A = U Sigma^beta and
              B = Sigma^(1-beta) (V^T S^-1). beta = 0.5 is the stored split.
              Columns with sigma_k = 0 (Surgeon clips negative values) are left
              unchanged.
  rotation    A <- A R, B <- R^T B with a Haar-random orthogonal R (QR of a
              Gaussian matrix, sign-corrected), drawn per layer from
              (rotate_seed, layer index, layer name), so a seed reproduces.

Called by ../G_svdllm_quant/quant_opt.py (--factor_scale, --factor_beta,
--rotate_seed). Changes weights in memory only; returns statistics that
quant_opt.py records with each result.
"""

import zlib

import torch


def _pairs(model):
    """(layer index, name, u_proj module, v_proj module) for every factor pair."""
    for i, layer in enumerate(model.model.decoder.layers):
        mods = dict(layer.named_modules())
        for name, mod in mods.items():
            if name.endswith("_u_proj"):
                v = mods.get(name[: -len("_u_proj")] + "_v_proj")
                if v is not None:
                    yield i, name[: -len("_u_proj")], mod, v


def random_orthogonal(r, seed):
    """Haar-distributed r x r orthogonal matrix in float64."""
    gen = torch.Generator().manual_seed(seed)
    q, t = torch.linalg.qr(torch.randn(r, r, generator=gen, dtype=torch.float64))
    return q * torch.sign(torch.diagonal(t)).unsqueeze(0)


def partial_rotation(r, seed, angle):
    """R = exp(angle * K / sqrt(r)) with K a random skew-symmetric matrix
    (off-diagonal entries N(0, 1)). angle = 0 is the identity; the rotation
    grows with angle and approaches a fully mixing rotation for large angle.
    Degree is reported as rotation_distance(R)."""
    gen = torch.Generator().manual_seed(seed)
    g = torch.randn(r, r, generator=gen, dtype=torch.float64)
    k = (g - g.T) / 2 ** 0.5
    return torch.linalg.matrix_exp(angle * k / r ** 0.5)


def rotation_distance(R):
    """||R - I||_F / sqrt(2r): 0 for the identity, about 1 for a Haar-random
    rotation (whose trace averages 0), up to sqrt(2) for R = -I."""
    r = R.shape[0]
    return ((R - torch.eye(r, dtype=R.dtype)).norm() / (2 * r) ** 0.5).item()


@torch.no_grad()
def apply(model, scale=None, beta=None, rotate_seed=None, rotate_angle=None):
    """Transform every factor pair in place. Returns summary statistics.
    rotate_angle=None uses a Haar-random rotation; a number uses
    partial_rotation() with that angle (needs rotate_seed)."""
    if rotate_angle is not None and rotate_seed is None:
        raise ValueError("rotate_angle needs rotate_seed")
    n = 0
    worst_prod = 0.0      # max relative change of A B after the transform (float32 storage)
    worst_orth = 0.0      # max off-diagonal of A^T A relative to its diagonal (beta assumes ~0)
    zero_sigma = 0
    rot_dist = []
    for i, name, U, V in _pairs(model):
        dev, dtype = U.weight.device, U.weight.dtype
        A = U.weight.data.double().cpu()
        B = V.weight.data.double().cpu()
        W0 = A @ B
        if scale is not None:
            A = A * scale
            B = B / scale
        if beta is not None:
            G = A.T @ A
            d = torch.diagonal(G).clone()
            off = (G - torch.diag(d)).abs().max() / d.max().clamp_min(1e-300)
            worst_orth = max(worst_orth, off.item())
            f = torch.ones_like(d)
            nz = d > 0
            zero_sigma += int((~nz).sum())
            f[nz] = d[nz] ** (beta - 0.5)      # sigma_k^(beta - 1/2), sigma_k = |A_k|^2
            A = A * f.unsqueeze(0)
            B = B / f.unsqueeze(1)
        if rotate_seed is not None:
            seed = (rotate_seed * 1_000_003 + i * 1_009 + zlib.crc32(name.encode())) % (2**63)
            if rotate_angle is None:
                R = random_orthogonal(A.shape[1], seed)
            else:
                R = partial_rotation(A.shape[1], seed, rotate_angle)
            rot_dist.append(rotation_distance(R))
            A = A @ R
            B = R.T @ B
        U.weight.data = A.to(device=dev, dtype=dtype)
        V.weight.data = B.to(device=dev, dtype=dtype)
        W1 = U.weight.data.double().cpu() @ V.weight.data.double().cpu()
        worst_prod = max(worst_prod, ((W1 - W0).norm() / W0.norm()).item())
        n += 1
    return {"pairs": n, "max_rel_product_change": worst_prod,
            "max_rel_offdiag_AtA": worst_orth if beta is not None else None,
            "zero_sigma_columns": zero_sigma if beta is not None else None,
            "mean_rotation_distance": sum(rot_dist) / len(rot_dist) if rot_dist else None}
