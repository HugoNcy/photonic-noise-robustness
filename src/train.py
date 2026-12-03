"""Training loop and multi-seed experiment runner for phase 1."""

import json
import time
from pathlib import Path

import torch
import torch.nn as nn

from data import random_input_numbers, two_gaussian
from losses import DEFAULT_SIGMAS, mmd_loss
from metrics import evaluate, noise_floor, reference_mmd
from models import ClassicalBaseline, Generator, count_parameters

MODEL_KINDS = {
    "hybrid_mzi": Generator,
    "classical": ClassicalBaseline,
}

# Offsets so that the latent seeds, the target seeds and the test seeds never overlap.
_TARGET_OFFSET = 1_000_000
_TEST_OFFSET = 2_000_000
_SEED_STRIDE = 10_000


def make_model(kind: str, seed: int) -> nn.Module:
    """Build a model of the given kind with a reproducible weight initialization."""
    torch.manual_seed(seed)
    return MODEL_KINDS[kind]()


def train(
    model: nn.Module,
    steps: int = 700,
    lr: float = 1e-2,
    batch: int = 256,
    seed: int = 0,
    sigmas: tuple[float, ...] = DEFAULT_SIGMAS,
    log_every: int = 50,
    verbose: bool = True,
) -> list[float]:
    """Train `model` with the MMD loss and return the loss at every step.

    At every step a fresh batch of latent noise *and* a fresh batch of target points
    are drawn, so the model learns the target distribution and not a fixed set of points.
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history: list[float] = []
    base = seed * _SEED_STRIDE
    t0 = time.time()

    for step in range(steps):
        z = random_input_numbers(batch, seed=base + step)
        target = two_gaussian(batch, seed=_TARGET_OFFSET + base + step)

        optimizer.zero_grad()
        loss = mmd_loss(model(z), target, sigmas=sigmas)
        loss.backward()
        optimizer.step()
        history.append(loss.item())

        if verbose and (step % log_every == 0 or step == steps - 1):
            print(f"step {step:4d}  loss = {loss.item():.4f}  ({time.time() - t0:.0f}s)")

    return history


def run_experiment(
    kinds: tuple[str, ...] = ("hybrid_mzi", "classical"),
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4),
    steps: int = 700,
    lr: float = 1e-2,
    batch: int = 256,
    n_test: int = 2048,
    sigmas: tuple[float, ...] = DEFAULT_SIGMAS,
    out_dir: str | Path | None = None,
    verbose: bool = False,
) -> dict:
    """Train every kind of model on every seed, evaluate on a held-out test set,
    and optionally save everything to `out_dir/results.json`."""
    floor = noise_floor(n=n_test, sigmas=sigmas)
    reference = reference_mmd(n=n_test, sigmas=sigmas)
    runs = []
    for kind in kinds:
        for seed in seeds:
            if verbose:
                print(f"=== {kind}  seed {seed} ===")
            model = make_model(kind, seed)
            history = train(model, steps=steps, lr=lr, batch=batch, seed=seed, sigmas=sigmas, verbose=verbose)
            metrics, _ = evaluate(model, n=n_test, seed=_TEST_OFFSET + seed, sigmas=sigmas)
            runs.append({
                "kind": kind,
                "seed": seed,
                "params": count_parameters(model),
                "history": history,
                **metrics,
            })

    results = {
        "config": {"steps": steps, "lr": lr, "batch": batch, "n_test": n_test, "sigmas": list(sigmas)},
        "noise_floor": floor,
        "reference_mmd": reference,
        "runs": runs,
    }
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "results.json").write_text(json.dumps(results, indent=1))
    return results
