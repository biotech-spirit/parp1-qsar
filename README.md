# QSAR Model for PARP1 Inhibitors

[![CI](https://github.com/biotech-spirit/parp1-qsar/actions/workflows/ci.yml/badge.svg)](https://github.com/biotech-spirit/parp1-qsar/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A reproducible QSAR study of PARP1 inhibition (ChEMBL 37, target CHEMBL3105, 3457 molecules): a Random Forest model on ECFP4 fingerprints, evaluated under a strict split that separates **both** Murcko scaffolds **and** publications — with an honest look at what the model can and cannot do.

*Russian version of this README: [README.ru.md](README.ru.md). Undergraduate course project (3rd year), Timofey Spirin.*

## Key results

The model distinguishes a promising chemical series from an unpromising one — but it does **not** rank analogues within a series, and the standard evaluation procedure hides this.

| Metric (test set) | Scaffold-only split | Strict split (scaffolds + publications) |
|---|---|---|
| Test molecules | 691 | 848 |
| ROC-AUC | 0.876 [0.829; 0.909] | **0.862** [0.657; 0.934] |
| RMSE (pIC50) | 0.818 [0.728; 0.944] | **0.913** [0.717; 1.129] |
| R² | 0.535 [0.432; 0.606] | **0.347** [−0.268; 0.465] |
| Spearman, whole test | 0.763 [0.691; 0.808] | 0.678 [0.344; 0.742] |
| **Spearman, within series** | 0.541 [0.161; 0.648] | **0.098 [−0.014; 0.248]** |

95% cluster-bootstrap confidence intervals (resampling whole series, not molecules).

**Why two splits?** Both splits separate Murcko scaffolds. They differ only in whether *publications* are separated too. Under the standard scaffold split, **99% of test molecules shared a publication** with the training set and 52% had a close structural analogue (Tanimoto ≥ 0.7) in it — the split looked honest and was not. Under the strict split these numbers are 0% and 1.4%. The "scaffold" column above is therefore a *measured estimate of how much the standard scaffold split inflates reported performance* on ChEMBL-like data.

**The honest headline.** Within a chemical series the model's ranking is indistinguishable from chance (Spearman 0.098, CI covers zero): for the practical medicinal-chemistry question "which analogue to synthesize next" this model is not usable. It is, however, usable for triaging *between* chemical classes. A data-imposed accuracy floor from identical fingerprints with different measured activities sits at roughly RMSE ≈ 0.08 log units (`results/noise_floor.txt`).

![Metrics with 95% cluster-bootstrap confidence intervals for both splits; axis labels in Russian: rows are ROC-AUC whole test, ROC-AUC within series, Spearman whole test, Spearman within series; blue circles = scaffold split, orange squares = strict split; dashed line = chance level](figures/fig4_метрики_с_интервалами.png)

*Figure: both splits compared with cluster-bootstrap 95% CIs. Within-series Spearman collapses to ~0.1 under the strict split while whole-test ROC-AUC stays high — the model separates series but does not rank inside them. (Figure labels are in Russian; an English-rendered version of this comparison is produced by `notebooks/story.ipynb`.)*

## Model

- **Features:** ECFP4 (Morgan fingerprints, radius 2, 2048 bits).
- **Model:** Random Forest, 300 trees, `max_features="sqrt"`, `min_samples_leaf=1`, seed 42; both a classifier (active at pIC50 ≥ 7.0) and a regressor (pIC50).
- **Selection:** hyperparameters chosen by scaffold-grouped cross-validation *inside the training part of each split separately*; each test set was opened exactly once.
- **Data:** 10162 raw ChEMBL records → 3457 molecules after cleaning (`results/cleaning_report.txt`).

## Matched molecular pairs

The MMP module analyses transformations using **only the training split**: 2670 molecules with activity values out of 2766, yielding **461,460 pairs**. Variable fragments are limited to 16 heavy atoms and at most 50% of a molecule. The main rules require at least five pairs and five distinct constant parts, with **Benjamini–Hochberg FDR q < 0.05**.

The report includes effect sizes and variability, robustness to stricter pair thresholds, the fraction of pairs measured within the same publication, and the minimum detectable effect. Rules based mostly on cross-publication comparisons are flagged as unsuitable for interpretation: those comparisons conflate structural changes with laboratory protocols and the chemistry studied in each paper. Statistical significance is not treated as practical importance.

See `results/mmp_transformations.txt`, `results/mmp_transformations.csv`, and `src/mmp_analysis.py`.

## Quickstart

```bash
git clone https://github.com/biotech-spirit/parp1-qsar.git
cd parp1-qsar
python -m venv .venv
# Windows:  .venv\Scripts\activate
# Linux/macOS:  source .venv/bin/activate
pip install -r requirements.txt
```

> `requirements.txt` pins versions built for Python 3.14 (the development environment); on other Python versions install the same packages without version pins. The full environment freeze, including Jupyter, is in `requirements-full-lock.txt`.

```bash
python src/run_all.py --download --fast   # download ChEMBL data + run the full pipeline
                                          # (--fast skips the slow cluster bootstrap;
                                          #  without --download, existing data/raw is reused)
python src/predict.py --train             # train & save the model (once, ~10 s)
python src/predict.py --smiles "O=c1[nH]c(=O)c2ccccc2c2ccccc12"   # predict pIC50 for a molecule
```

The pipeline is a chain of ~14 scripts with a strict order; `run_all.py` runs them in that order, checks inputs before each stage, and logs timings to `results/run_all_log.txt`. Every child stage uses the same Python interpreter as `run_all.py`, so the commands work in an activated venv on Windows, Linux, and macOS. To run stages individually, see the rebuild order in `results/README.md`. `predict.py` also reports the Tanimoto similarity to the nearest training molecule and warns when a query is outside the applicability domain.

To explore the results without any training, open the executed showcase notebook:

```bash
jupyter lab notebooks/story.ipynb
```

It loads the committed result tables (`results/*.csv`) and rebuilds the key figures in under two minutes — no model fitting.

## Repository structure

| Path | Contents |
|---|---|
| `src/` | All pipeline scripts (download, cleaning, splits, training, evaluation, figures) |
| `data/` | Not stored in git: `raw/` is downloaded by `src/download_chembl.py`, `processed/` is rebuilt by the cleaning/split scripts |
| `results/` | All result tables and reports; see `results/README.md` for a map and the rebuild order |
| `results/СВОДНЫЕ_ТАБЛИЦЫ.md` | Eleven publication-ready summary tables (in Russian) |
| `results/проверки/` | Audit trail: protocols of every verification behind the claims |
| `figures/` | Figures as PNG (300 dpi) and PDF (vector), labels in Russian |
| `notebooks/story.ipynb` | Executed showcase notebook: the whole story in three figures, no retraining |
| `tests/` | Pytest suite (runs in CI on every push; no data required) |

## Data

Source: **ChEMBL 37**, target **CHEMBL3105** (PARP1). Raw data are not redistributed with this repository; re-download them with `src/download_chembl.py`. ChEMBL data are available under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) — if you use the data, please attribute ChEMBL accordingly. Details and the exact query: see [DATA.md](DATA.md).

## Documentation

The working documents below are **in Russian** (the project's working language). See the [documentation index](docs/README.md) for the recommended reading order and links to the verification reports.

| File | Purpose |
|---|---|
| `CLAUDE.md` | Working rules, decisions with rationale, all key numbers |
| `route_map.md` | Map of the pipeline: what is done and what is verified at each step |
| `doubts.md` | Open questions, ranked by importance to the conclusions |
| `notes.txt` | Chronological lab journal, including mistakes and reverted conclusions |
| `PLAN_DORABOTKI.md` | Improvement plan |

## License

Code in this repository is released under the [MIT License](LICENSE). ChEMBL data remain under CC BY-SA 3.0 (see above).

## Citation

If you use this work, please cite it as (machine-readable metadata in [CITATION.cff](CITATION.cff)):

> Spirin, T. (2026). *QSAR model for PARP1 inhibitors: honest evaluation under a strict scaffold-and-publication split.* Course project. GitHub: `parp1-qsar`.
