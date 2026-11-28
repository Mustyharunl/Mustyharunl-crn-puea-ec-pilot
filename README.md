# Evolutionary multi-objective design of an open-set PUEA detector: pilot

Python port of a CNN-GRU + OpenMax-style open-set detector for primary user emulation attacks (PUEA) in
cognitive radio networks (originally written in MATLAB for an M.Eng. thesis), together with from-scratch
implementations of **NSGA-II**, **differential evolution (DE/rand/1/bin)**, random search and a
weighted-sum-DE baseline, and a small pilot comparing them on a fully enumerated benchmark.

## Honest scope
* All data are **simulated**. This is a **pilot**, not a full study.
* Results from this Python port are **not** the thesis results. The thesis detector was MATLAB; run
  `scripts/fidelity_check.py` to see how closely this port reproduces it, and report both.
* The decision space is small (192 configurations) so that every configuration can be trained once and the
  optimisers can be compared against the **known** Pareto front. One training run per configuration means
  the stored objectives are noisy; this is a limitation.
* Design-phase objectives use a **pseudo-unknown family (8-PSK)**; the final unknown family (16-QAM) is used
  only for report-only test metrics and never during search.
* `--fsk-mode matlab` reproduces the thesis generator: with the default `SymbolRate` (100 in the author's MATLAB)
  the 8-FSK tones all alias to one frequency, so the 'KnownPUEA' class is an unmodulated tone that carries no
  symbol information (author's MATLAB check: std = 1.0002 over 3200 samples). `--fsk-mode corrected` generates
  proper 8-FSK and is the recommended benchmark going forward.
* Differences from MATLAB: PyTorch GRU reset-gate placement, L2 implemented as Adam `weight_decay`, Weibull
  fit by `scipy.stats.weibull_min` (MLE), Rayleigh gain via sum-of-sinusoids. OpenMax is the thesis variant
  (re-calibrates softmax probabilities), not the original logit-based OpenMax.

## Findings so far (Python port, trained on data exported from the original MATLAB pipeline)
* The port reproduces thesis-level behaviour in some runs (one run: unknown-attack recall 99.92 %, AUROC 0.985,
  false-alarm rate 0.42 at -10 dB) but **not reliably**: ten trainings with different seeds gave unknown-attack
  recall of 38-99 % (mean 67 %, median 76 %) and AUROC 0.56-0.99, while closed-set accuracy stayed >= 99.78 %.
* Dropping the (uninformative) Alpha Peak feature did not remove the instability (5 seeds, recall 33-98 %).
* Simulator audit: with the default `SymbolRate` the 8-FSK class collapses to a single tone; the cycle-frequency
  grid has no zero bin, so the Alpha Peak feature is a random +-20,408 sign; per-signal power normalisation
  removes the amplitude effect of fading.
* These runs are from the Python port. They have not yet been repeated with different seeds in the original MATLAB code.
* The MATLAB-exported thesis data are not included in this repository.

## Setup (Anaconda, Windows)
```
conda create -n pilot python=3.11
conda activate pilot
pip install numpy scipy scikit-learn pandas matplotlib
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

## Run
```
python tests/run_tests.py            # EC algorithms (about 3 minutes)
python tests/test_crn.py             # data generator, features, OpenMax port (seconds)
python scripts/make_dataset.py --fsk-mode matlab        # about 1 minute
python scripts/fidelity_check.py --data data/crn_puea_matlab.npz
python scripts/build_table.py --data data/crn_puea_matlab.npz --epochs 8   # hours; resumable
python scripts/run_search.py --table results/table.csv --budget 40 --runs 30
```
`scripts/make_mock_table.py` writes a SYNTHETIC table used only to test the harness; its outputs are
prefixed `MOCK_` and must never be cited.

## Layout
`crnpuea/` data generator, features, detector, OpenMax, metrics - `ec/` NSGA-II, DE, indicators, problems -
`scripts/` entry points - `tests/` tests.
