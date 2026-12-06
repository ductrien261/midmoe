# A Multimodal Hierarchical Mixture of Experts for Cross-Sectional Stock Ranking
[![DOI](https://zenodo.org/badge/github/1481919124.svg)](https://doi.org/10.5281/zenodo.24778483)

This repository contains the code for **MIDMoE** (multimodal-information-driven mixture of experts), a model for daily cross-sectional stock ranking built around a *market cube*: a three-dimensional volume that arranges sector-ordered stocks, technical indicators and look-back days, encoded with 3D convolutions. It accompanies the manuscript

> Duc Trien Nguyen and Lam Mai. *A Multimodal Hierarchical Mixture of Experts for Cross-Sectional Stock Ranking.* Submitted to *Discover Artificial Intelligence* (under review).

The repository covers every step reported in the paper: data construction for the U.S. and Vietnamese markets, the model and all baselines, hyperparameter selection, the main comparison, statistical tests, ablations, execution and cost analysis, and the transfer experiment.

---

## Contents

- [Repository structure](#repository-structure)
- [Pipeline](#pipeline)
- [Notebooks and the results they produce](#notebooks-and-the-results-they-produce)
- [Data](#data)
- [Reproducing the results](#reproducing-the-results)
- [Evaluation protocol](#evaluation-protocol)
- [Third-party code](#third-party-code)
- [Citation](#citation)
- [License](#license)

---

## Repository structure

```
midmoe/
├── notebooks/            # Kaggle notebooks, in the order they are run (see below)
├── src/
│   └── midmoe_core.py    # shared module: data loading, evaluation, models, training, statistical tests
├── requirements.txt
├── CITATION.cff
├── LICENSE
└── README.md
```

`src/midmoe_core.py` is identical to the module written by the notebook `midmoe-p2-core` (version `p2-core-9`). All model and evaluation notebooks import this module, so every reported number is produced by the same implementation of the portfolio, the metrics and the tests. Its main parts are:

| Part | Contents |
|---|---|
| Data | `load_market` (U.S. and Vietnamese cubes, labels for both horizons), `split_tail` (validation split with embargo) |
| Evaluation | top-*K* portfolios for one-day and five-day horizons (`weights_topk`, `weights_h5`), Sharpe ratio, cumulative return, maximum drawdown, turnover, transaction costs, nDCG@5 (`evaluate`) |
| Statistics | paired circular block bootstrap (`block_bootstrap_index`, `boot_sharpe`, `paired_tests`), Holm correction (`holm`) |
| MIDMoE | market encoders (`MarketConv3D`, `MarketConv2D`, `MarketConvFlatten1D`), news and graph encoders, `DIT`, `FourierMLPExpert`, `MiddleExpert`, `SSAMLevel`, `MarketMoE` |
| Baselines | MLP, LSTM, Transformer, GCN, GAT, LightGBM, DHMoE (`DHMoEPaper`), MASTER, StockMixer |
| Training | `train_rank_model` and model-specific training loops, multi-GPU job runner (`run_parallel`) |

## Pipeline

```mermaid
flowchart LR
    subgraph Data
        P0[p0-check-news-time]
        VNP[vn-data-prepare] --> P1V[p1-vn-data]
        P1U[p1-us-data]
    end
    P1U --> CORE[p2-core]
    CORE --> NEWS[p2-news-sentiment]
    CORE --> TUNE[p2-tune]
    CORE --> MS[p2-master-stockmixer]
    TUNE --> FIN[p2-final]
    NEWS --> FV2
    FIN --> FV2[p2-final-v2]
    MS --> FV2
    FV2 --> ABL[p2-ablation]
    FV2 --> EVAL[p3-eval]
    FV2 --> FIG[p5-figures]
    P1V --> VN[p4-vn-transfer]
    TUNE --> VN
    NEWS --> VN
```

Each notebook reads the outputs of the notebooks it depends on as Kaggle inputs; files are located with `glob('/kaggle/input/**/<file>', recursive=True)`, so the folder names of the inputs do not matter.

## Notebooks and the results they produce

| Step | Notebook | What it does | Results in the paper |
|---|---|---|---|
| 0 | `midmoe-p0-check-news-time` | Checks the publication timestamps and time zones of the U.S. and Vietnamese news | Alignment rules in Sec. 4.1 |
| 0 | `midmoe-vn-data-prepare` | Retrieves the Vietnamese ticker list (vnstock) and collects news articles from CafeF | Raw Vietnamese articles (only the ticker list and the articles are used; the later phases belong to the original submission) |
| 1 | `midmoe-p1-us-data` | Selects the U.S. universe on 2015–2017 only, aligns headlines with the 16:00 ET close, computes indicators on adjusted prices, builds the sector graph, normalizes on the training years and builds the market cubes and labels for both horizons | Sec. 4.1–4.2, Table 3 |
| 1 | `midmoe-p1-vn-data` | Same steps for 76 Vietnamese stocks (liquidity filter on 2022–2024, alignment with the 14:45 close, PhoBERT embeddings) | Sec. 4.1, Table 3 |
| 2 | `midmoe-p2-core` | Writes `midmoe_core.py`, checks the MASTER and StockMixer classes against the official code, downloads the market index features used by MASTER, and runs a one-epoch smoke test | — |
| 2 | `midmoe-p2-news-sentiment` | Scores every U.S. headline with FinBERT and builds ten daily sentiment features per stock | News features in Sec. 3.3 and 4.1 |
| 2 | `midmoe-p2-tune` | Common tuning budget: up to seven configurations × three seeds per model, selected on the 2018 validation year | Table 4, Sec. 4.5; the MIDMoE configurations are counted as trials in the deflated Sharpe ratio |
| 2 | `midmoe-p2-master-stockmixer` | Tunes and trains MASTER and StockMixer with their original objectives | Baselines in Table 5 |
| 2 | `midmoe-p2-final` | Trains the selected configurations with ten seeds at both horizons | Predictions reused by `p2-final-v2` |
| 3 | `midmoe-p2-final-v2` | Final runs (all neural baselines with the ranking loss of MIDMoE, DHMoE with both objectives), test-year tables, paired tests with Holm correction, model confidence set, PSR and DSR | Tables 5 and 6, Sec. 5.1–5.2 |
| 4 | `midmoe-p2-ablation` | 21 ablation variants × ten seeds at the daily horizon, tested against the full model | Table 8, Sec. 5.4 |
| 4 | `midmoe-p3-eval` | Rule-based strategies, next-open execution, and the 2020 out-of-period check | Tables 5 and 7, Sec. 5.3 |
| 4 | `midmoe-p4-vn-transfer` | U.S. source models, six transfer conditions × two horizons × ten seeds, data-budget runs, non-inferiority tests | Table 9, Sec. 6 |
| 5 | `midmoe-p5-figures` | All figures of the paper | Figures |

The notebooks are stored with their outputs, so the printed tables can be checked without re-running them. Code comments and notebook headings are written in Vietnamese.

## Data

The processed data are available on Kaggle: **[dtrienn/midmoe-processed-data](https://www.kaggle.com/datasets/dtrienn/midmoe-processed-data)**. For both markets they include the look-back windows and labels for both horizons, the normalized features, the market cubes, the news sentiment features, the industry graphs, the ticker lists and the split dates.

The dataset keeps the folder names expected by the code:

| Folder | Produced by | Contents |
|---|---|---|
| `us_v2/` | `midmoe-p1-us-data` | U.S. cubes and labels (`train`, `val`, `test`, `y2020`), ticker order, sector map and graph, normalization parameters, universe selection log, news alignment report |
| `vn_v2/` | `midmoe-p1-vn-data` | Vietnamese cubes and labels (`train`, `test`), ticker order, industry graph, normalization parameters, news alignment report |
| `news_sent/` | `midmoe-p2-news-sentiment` | Ten daily FinBERT sentiment features per U.S. stock for each split |

Headline and article texts and raw prices are not included. Notebooks that need them (`p1-*`, `p2-news-sentiment`, and the next-open evaluation in `p3-eval`) rebuild them from the original sources.

The raw data come from public sources and are not redistributed:

| Source | Used for |
|---|---|
| [Massive Stock News Analysis DB for NLP Backtests](https://www.kaggle.com/datasets/miguelaenlle/massive-stock-news-analysis-db-for-nlpbacktests) | U.S. news headlines (2015–2019) |
| [Yahoo Finance](https://finance.yahoo.com) via `yfinance` | U.S. prices, sector classifications, index features for MASTER |
| [vnstock](https://github.com/thinh-vu/vnstock) | Vietnamese prices and ICB industry classifications |
| [CafeF](https://cafef.vn) | Vietnamese news articles |

| Market | Stocks | Train | Validation | Test |
|---|---|---|---|---|
| U.S. | 150 | 2015–2017 | 2018 | 2019 |
| Vietnam | 76 | 2022–2024 (last 20% used for validation, 5-window embargo) | — | 2025 |

## Reproducing the results

### On Kaggle (recommended)

1. Import a notebook into Kaggle (*File → Import Notebook*).
2. Add as inputs the outputs of the notebooks it depends on (see the pipeline above) or the processed dataset.
3. Set the accelerator to **GPU T4 ×2** for training notebooks (jobs are distributed over both GPUs, one process per GPU); data and evaluation notebooks run on CPU.
4. Enable Internet for notebooks that download prices or pretrained language models.
5. Run all cells.

Running from the processed dataset, steps 2–5 can be reproduced without the raw data.

### Locally

```bash
git clone https://github.com/ductrien261/midmoe.git
cd midmoe
pip install -r requirements.txt
```

`midmoe_core.load_market(market, root=...)` searches `root` recursively for the data files, so the processed dataset can be placed in any folder and passed as `root` (the notebooks use `/kaggle/input`).

### Notes on reproducibility

- The deflated Sharpe ratio counts N = 21 MIDMoE configurations: the seven tuning configurations in `midmoe-p2-tune` and fourteen revisions and news variants examined while preparing the final model. The notebooks of these intermediate revisions are not included; the final model is trained in `midmoe-p2-final-v2`.
- Every model is trained with ten seeds (0–9), and inference is deterministic (no noise is added at prediction time).
- `p2-final-v2` reloads the predictions of earlier runs whose configuration is unchanged and asserts that a re-trained reference job reproduces them (maximum deviation below 1e-5).
- Prices are downloaded from Yahoo Finance at run time; Yahoo may revise adjusted prices, which can cause small differences in the rebuilt data. The processed dataset fixes the data used in the paper.
- CafeF may block automated access, so the crawler in `midmoe-vn-data-prepare` is provided for transparency and may not run unchanged.

## Evaluation protocol

- **Horizons:** one day (*h* = 1) and five days (*h* = 5), both fixed before the experiments and always reported together.
- **Portfolio:** equal-weight top-5 stocks; at *h* = 5 the capital is split into five staggered tranches, each held for five days.
- **Metrics:** annualized Sharpe ratio, cumulative (compounded) return, maximum drawdown, turnover, Sharpe ratio after 10 bps per unit traded, nDCG@5; next-open execution as an implementable variant.
- **References:** equal-weight portfolio of all stocks, random ranking, short-term reversal and momentum rules.
- **Tests:** paired circular block bootstrap (2,000 resamples, blocks of 5 and 10 days) with Holm correction over the eleven learned baselines, model confidence set, probabilistic and deflated Sharpe ratios (N = 21 trials).

## Third-party code

- **MASTER** (Li et al., AAAI 2024) and **StockMixer** (Fan and Shen, AAAI 2024): the model classes in `midmoe_core.py` are taken from the official repositories [SJTU-DMTai/MASTER](https://github.com/SJTU-DMTai/MASTER) and [SJTU-DMTai/StockMixer](https://github.com/SJTU-DMTai/StockMixer), and `midmoe-p2-core` checks that their outputs match the original code. Please refer to these repositories for their licenses.
- **DHMoE** (Chen et al., 2025): no public implementation is available; `DHMoEPaper` re-implements the architecture from the published description.
- **FinBERT** ([ProsusAI/finbert](https://huggingface.co/ProsusAI/finbert)) and **PhoBERT** ([vinai/phobert-base](https://huggingface.co/vinai/phobert-base)) are loaded from the Hugging Face Hub.

## Citation

If you use this code, please cite the paper (the reference will be updated after publication):

```bibtex
@article{nguyen2026midmoe,
  author  = {Nguyen, Duc Trien and Mai, Lam},
  title   = {A Multimodal Hierarchical Mixture of Experts for Cross-Sectional Stock Ranking},
  journal = {Discover Artificial Intelligence},
  year    = {2026},
  note    = {Under review}
}
```

## License

The code in this repository is released under the [MIT License](LICENSE), except for the third-party components listed above, which remain under the terms of their original licenses.
