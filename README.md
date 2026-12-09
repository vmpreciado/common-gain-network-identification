# Identifying Directed Networks from Common Gain Perturbations

Computational materials and technical companion for the paper by Victor M. Preciado.

[Download the full referee package](https://github.com/vmpreciado/common-gain-network-identification/releases/download/v1.0.0/TCNS_reviewer_materials.zip) or [read the seven-page technical companion](Preciado_TCNS_technical_companion.pdf).

The ZIP contains the tagged verification code, the saved fits for Table I, and all 198 sets of sufficient output moments, omission masks, and competing networks for Section VI. It also contains the original portable Git snapshot. The simulations and fitting routines are in `reproduction/`. The primary protocol, frozen calibration tables, and their recorded hashes are in `evidence/`.

## Reproduce Table I and the omitted-edge audit

Extract the full referee package. From the directory containing this README, use Python 3.12 and run

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python replay_table_i.py
python verify_followup.py --archive TCNS_confidence_witnesses.zip
```

The first command after installation reads the saved score matrices from 720 calibration fits and 720 held-out fits. It reconstructs the drift cutoffs, checks all 720 held-out graph maxima and minima, applies both frozen calibrations, and recalculates the matched-risk columns. It prints all nine rows of Table I and checks them against the typeset table. This replay starts after optimization.

The second command checks the measured moments against each competing graph. All 198 recordings admit a competitor with an omitted weight above 0.40. The generating parameters themselves pass the joint test on 179 of the 180 original recordings and all 18 extensions. The featured eight-day case is the sole exception. Its normalized score is 1.00494 against a cutoff of one. The discovery estimator missed no nonzero edge in that recording, and its computed upper limit was infinite. The companion also embeds that individual example and its two verifiers.

## Computational snapshot

The original analysis snapshot is Git commit [`0dc61d2e0737`](https://github.com/vmpreciado/common-gain-network-identification/commit/0dc61d2e07370fb9d59820ba06da23429dc4eac3). The release adds the fit replay, documentation, and companion. To verify the files after extracting the full package, run `shasum -a 256 -c SHA256SUMS.txt` from its root.
