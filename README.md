# Which promotion numbers should a retailer trust?

Replication files for the paper "Which promotion numbers should a retailer trust? Lessons from combining AI promotion analytics on two grocery chains".

This repository holds the analysis scripts, the dated analysis plans (written before each test was run) and the result logs. Every number in the paper comes from these logs.

## Data (not included)

Both datasets are public and must be downloaded from their sources:

- **FreshRetailNet-50K** — described in Wang et al. (2025), arXiv: 2505.16319, https://doi.org/10.48550/arXiv.2505.16319
- **Corporación Favorita Grocery Sales Forecasting** — Kaggle, https://www.kaggle.com/competitions/favorita-grocery-sales-forecasting

## Folders

```
plans/     dated analysis plans, one per test, written before the test was run
scripts/   analysis scripts, numbered in the order they were run
inputs/    small helper files produced by earlier analyses and read by some scripts
logs/      the log (*_log.txt) and results file (*_results.json) written by each script
figures/   the script that draws Figures 1-3
```

## Scripts

| Script | What it does | Where in the paper |
|---|---|---|
| ch6_01_harmonise_v1.py | Builds the 90-day sample of the main retailer | Section 3.1 |
| ch6_02_fe_resid_v1.py | Removes product, store and date effects (input to scripts 03 and 04) | Sections 3.2, 4.1 |
| ch6_03_depth_v1.py | Effect of discount depth under three weightings; weighting identity | Section 4.1; Appendix A |
| ch6_04_binary_batch_v1.py | Effect of any promotion, batch estimators; reversed-coding identity | Section 4.1; Table 1 |
| ch6_05_stream_v1.py | Streaming estimate against batch estimates on the same transactions | Sections 4.1, 4.3 |
| ch6_06_ch5_ladders_v1.py | One-week specifications, changing one choice at a time | Table 1 |
| ch6_07_ablationA_real_v1.py | Top product group in the June stream; promotion-list values (main and null data) | Section 4.2; Figure 2(a); Table 2 |
| ch6_07b_decision_explore_v3.py | Volume and effect behind each promotion list (exploratory) | Table 2; Supplementary S3 |
| ch6_08_ablationA_semisynth_v1.py | Simulations: accuracy of group effects in the stream | Supplementary S3 |
| ch6_09_ablationB_real_v2.py | Weekly drift detector, maintenance policies and validity gate (main retailer) | Section 4.3; Table 3; Figure 3(a) |
| ch6_10_ablationB_semisynth_v2.py | Simulations with injected changes | Section 4.3 |
| ch6_11_targeting_v2.py, ch6_11b_targeting_estimability_v1.py | Targeting test on expected extra units | Supplementary S3 |
| ch6_12_productaware_real_v1.py, ch6_13_productaware_semisynth_v1.py, ch6_13b_productaware_period_v1.py | Product-aware stream | Supplementary Table S2 |
| ch6_14_favorita_check_v2.py | Second chain: sample and suitability check | Sections 3.1, 3.3 |
| ch6_15_favorita_concentration_v1.py | Second chain: concentration over time | Section 4.2; Figure 2(b) |
| ch6_16_favorita_stream_v1.py | Second chain: streaming against batch estimates | Section 4.3 |
| ch6_17_favorita_gate_v1.py | Second chain: drift detector and validity gate | Section 4.3; Table 3; Figure 3(b) |
| figures/jrcs_figs_v3.py | Draws Figures 1-3 from the logged numbers | Figures 1-3 |

## How to run

Python 3 with numpy, pandas, scipy, scikit-learn, pyarrow and matplotlib. Each script states at its top which input files it needs, how long it takes and how much memory it uses. Change the folder paths at the top of each script to your own. Run the scripts in numbered order; each writes a log and a results file, and checks its own key values (PASS/FAIL lines in the log).

## Plans

Each test's sample, hypotheses and decision rules were written in a dated plan before the test was run. These are internal documents, published here so that the record can be checked; they were not entered on a public registry. Analyses designed after related results had been seen are marked as exploratory in the scripts and in the paper.

## Licence

Code: MIT License (see LICENSE).
