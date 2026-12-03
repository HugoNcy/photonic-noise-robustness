import torch

# Target distribution of phase 1: two 2D gaussian blobs of std 0.3, centered at (-1, 0) and (1, 0).
BLOB_CENTERS = torch.tensor([[-1.0, 0.0], [1.0, 0.0]])
BLOB_STD = 0.3

# Dimension of the latent noise fed to the generator (one number per circuit mode).
LATENT_DIM = 6


def two_gaussian(n: int, seed: int = 0) -> torch.Tensor:
    """Sample n points from the two-gaussian target distribution (balanced mixture).

    The same seed always gives the same points, which makes results reproducible.
    Use a different seed at every training step to sample the *distribution* rather
    than a fixed set of points.
    """
    g = torch.Generator().manual_seed(seed)

    # Standard normal samples, scaled to std 0.3 and shifted to each center.
    blob_a = torch.randn(n // 2, 2, generator=g) * BLOB_STD + BLOB_CENTERS[0]
    blob_b = torch.randn(n - n // 2, 2, generator=g) * BLOB_STD + BLOB_CENTERS[1]

    return torch.cat([blob_a, blob_b], dim=0)


def random_input_numbers(n: int, seed: int = 0, dim: int = LATENT_DIM) -> torch.Tensor:
    """Sample n latent vectors of size dim from a standard normal distribution."""
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, dim, generator=g)
