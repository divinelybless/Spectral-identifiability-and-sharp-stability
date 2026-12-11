# Spectral identifiability and sharp stability under restricted quantum variational observations

Numerical source code and results accompanying the revised mathematical physics manuscript by Dorcas Attuabea Addo. The public deposit covers the paper on sharp order-dependent stability of restricted Rayleigh-energy observations. The independent known-Hamiltonian VQE curvature-certification project is outside this paper's scope. All numerical data are classical simulations, not experimental quantum-device measurements.

## Reproduce

Use Python with the package versions in `requirements.txt` (the executed environment is recorded in `environment.json`). From the repository root:

```sh
python -m pip install -r requirements.txt
OPENBLAS_NUM_THREADS=1 python stability_experiment.py
OPENBLAS_NUM_THREADS=1 python generic_probe_experiment.py
python make_main_tables.py
```

`stability_experiment.py` performs the deterministic sharpness sweep (180 points), the designed model comparison (2,400 conditional draws) and the exact alias/identical-model controls (1,200 conditional draws). `generic_probe_experiment.py` tests 12 independent nominal Hamiltonians and 48 off-threshold alternative pairs, with 19,200 conditional draws including controls, and evaluates the crossing derivative and tightened-bound vacuity thresholds. `spectral_common.py` contains shared numerical and calibrated measurement routines. `make_main_tables.py` regenerates the three numerical tables. The seeds are fixed; floating-point eigenspaces and pseudorandom draws may differ slightly across numerical-library/platform versions. Repeated measurement draws are not independent problem instances.

## Archived data

`data/full_numerical_results.zip` contains all current trial-level CSV records, deterministic scaling data, spectral crossing checks, summary CSVs, generated LaTeX tables, the scaling figure and environment information. Extract it in the repository root to inspect the original full outputs without recomputing them:

```sh
unzip -o data/full_numerical_results.zip
sha256sum -c data/SHA256SUMS.txt
```

Key numerical summary files and the main tables are also available directly in `results/`. Code and data were generated with the numerical assumptions described in the manuscript; no quantum advantage or hardware performance claim is made. The archive has no assigned Zenodo DOI at present.
