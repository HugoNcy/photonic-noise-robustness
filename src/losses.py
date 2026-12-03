import torch

# Kernel bandwidths used by default. The target blobs have std 0.3 and are 2 apart,
# so we need bandwidths both smaller than 0.3 (to see the shape of a blob) and
# larger than 1 (to see where the blobs are). A single sigma=1 kernel cannot tell a
# well-spread blob from points collapsed onto its center (see docs/ for numbers).
DEFAULT_SIGMAS: tuple[float, ...] = (0.1, 0.3, 1.0, 3.0)


def mmd_loss(
    x: torch.Tensor,
    y: torch.Tensor,
    sigmas: float | tuple[float, ...] = DEFAULT_SIGMAS,
    unbiased: bool = False,
) -> torch.Tensor:
    """Maximum Mean Discrepancy between two samples, with a multi-scale RBF kernel.

    Args:
        x: generated points, shape (n, d).
        y: target points, shape (m, d).
        sigmas: one bandwidth or a tuple of bandwidths. The MMD of each bandwidth is summed.
        unbiased: if True, drop the diagonal terms k(x_i, x_i) and k(y_j, y_j) of the
            within-sample kernel matrices. The unbiased estimator can be slightly negative
            near convergence; the biased one is always >= 0 but has a constant offset.
    """
    if isinstance(sigmas, (int, float)):
        sigmas = (float(sigmas),)

    # Squared distances are computed once and reused for every bandwidth.
    dxx = squared_distance(x, x)
    dyy = squared_distance(y, y)
    dxy = squared_distance(x, y)

    total = x.new_zeros(())
    for sigma in sigmas:
        kxx = kernel(dxx, sigma)
        kyy = kernel(dyy, sigma)
        kxy = kernel(dxy, sigma)
        if unbiased:
            exx = _offdiag_mean(kxx)
            eyy = _offdiag_mean(kyy)
        else:
            exx = kxx.mean()
            eyy = kyy.mean()
        total = total + exx + eyy - 2 * kxy.mean()
    return total


def squared_distance(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Pairwise squared euclidean distances, returns a (n, m) tensor."""
    diff = x.unsqueeze(1) - y.unsqueeze(0)  # every pair x_i - y_j, shape (n, m, d)
    return (diff ** 2).sum(dim=-1)


def kernel(sq_dist: torch.Tensor, sigma: float) -> torch.Tensor:
    """RBF (gaussian) kernel applied to pre-computed squared distances."""
    return torch.exp(-sq_dist / (2 * sigma ** 2))


def _offdiag_mean(k: torch.Tensor) -> torch.Tensor:
    """Mean of a square matrix without its diagonal."""
    n = k.shape[0]
    return (k.sum() - k.diagonal().sum()) / (n * (n - 1))
