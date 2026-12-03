# Mesh comparaison in hybrid photonic generative models

Student research project by **Hugo**, **Niels** and **Tony**.

## Research question

The goal of this project is to compare two different mesh structures in classical-quantum generative models: **MZI mesh**, using Clements decomposition, and **tritter mesh**. Our question is the following: 

> At the same number of trainable parameter, do **MZI mesh** and **tritter mesh** have the same generative expressivity?

We use a classical PyTorch network with a photonic quantum layer using [MerLin](https://github.com/merlinquantum/merlin) (Quandela's QML layer on top of [Perceval](https://perceval.quandela.net/)), training over MDD (Maximum Mean Discrepancy) loss.
 
This project does *not* aim to prove a quantum advantage. We are just comparing two different mesh types, to see if one has an advantage over the other.

A full pedagogical explanation of the project (linear optics, Fock states, MMD loss, ...) is in the `docs/` folder.

> *Disclaimer: AI was used in this project, mostly to review written code and give us insight and explanation about how some tools and concepts are working. But otherwise, everything was written by hand. You can find the agents and skills used in the `.claude/` folder (those are taken from the [ECC](https://github.com/affaan-m/ecc) repository). We also used a custom-built [MCP server](https://github.com/TonyPansera/merlin-perceval-mcp) on top of that.*

## How to read this repository

- `docs/detailed_description.md`: the full explanation of the project, phase by phase (what we do, why, and the results). Start here.
- `src/`: the code used by the notebooks.
  - `data.py`: target distribution (two 2D gaussians) and latent noise.
  - `models.py`: the photonic layer (`QuantumCircuit`), the hybrid generator (`Generator`) and a purely classical baseline (`ClassicalBaseline`).
  - `losses.py`: the multi-scale MMD loss.
  - `train.py`: training loop and multi-seed experiment runner.
  - `metrics.py`: noise floor, test MMD, per-blob statistics, plots.
- `notebooks/phase_1.ipynb`: narrative notebook of phase 1 (trains one model live, then reads the multi-seed results).
- `scripts/run_phase1.py`: reproduces the multi-seed experiment and writes `results/phase1/results.json`.
- `tests/`: unit tests, run them with `python -m pytest`.

> Note on the repository name: the project started as a study of noise robustness (kept as an optional phase 4), then focused on the MZI vs tritter comparison.

## Installing the environment

We run this project on Python 3.12, Perceval 1.2.4 and MerLin 0.4.0 (see `requirements.txt`). Make sure you have `python3.12` and `git` installed.

1. Clone the repository:
```bash
git clone https://github.com/HugoNcy/photonic-noise-robustness.git
cd photonic-noise-robustness
```

2. Create the virtual environment and install the libraries:
```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

3. Register the environment as a Jupyter kernel:
```bash
python -m ipykernel install --user --name qlm-photonic --display-name "Python (qlm-photonic)"
```

4. Launch Jupyter (with the venv still activated) and select the **Python (qlm-photonic)** kernel:
```bash
jupyter lab
```


