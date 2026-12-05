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

Scripts were renamed for this repository; their code is unchanged. The logs keep the original names, given in the last column, so each log can be matched to its script.

| Script | What it does | Where in the paper | Original name (as in the logs) |
|---|---|---|---|
| 01_build_sample.py | Builds the 90-day sample of the main retailer | Section 3.1 | ch6_01_harmonise_v1.py |
| 02_fixed_effect_residuals.py | Removes product, store and date effects (input to scripts 03 and 04) | Sections 3.2, 4.1 | ch6_02_fe_resid_v1.py |
| 03_discount_depth_weighting.py | Effect of discount depth under three weightings; weighting identity | Section 4.1; Appendix A | ch6_03_depth_v1.py |
| 04_promotion_effect_batch.py | Effect of any promotion, batch estimators; reversed-coding identity | Section 4.1; Table 1 | ch6_04_binary_batch_v1.py |
| 05_streaming_vs_batch.py | Streaming estimate against batch estimates on the same transactions | Sections 4.1, 4.3 | ch6_05_stream_v1.py |
| 06_specification_steps.py | One-week specifications, changing one choice at a time | Table 1 | ch6_06_ch5_ladders_v1.py |
| 07_product_groups_stream.py | Top product group in the June stream; promotion-list values (main and null data) | Section 4.2; Figure 2(a); Table 2 | ch6_07_ablationA_real_v1.py |
| 07b_promotion_list_volume.py | Volume and effect behind each promotion list (exploratory) | Table 2; Supplementary S3 | ch6_07b_decision_explore_v3.py |
| 08_product_groups_simulation.py | Simulations: accuracy of group effects in the stream | Supplementary S3 | ch6_08_ablationA_semisynth_v1.py |
| 09_model_maintenance.py | Weekly drift detector, maintenance policies and validity gate (main retailer) | Section 4.3; Table 3; Figure 3(a) | ch6_09_ablationB_real_v2.py |
| 10_model_maintenance_simulation.py | Simulations with injected changes | Section 4.3 | ch6_10_ablationB_semisynth_v2.py |
| 11_targeting_test.py | Targeting test on expected extra units | Supplementary S3 | ch6_11_targeting_v2.py |
| 11b_targeting_estimability.py | Products whose effect cannot be estimated in the test month | Supplementary S3 | ch6_11b_targeting_estimability_v1.py |
| 12_product_aware_stream.py | Product-aware stream, real data | Supplementary Table S2 | ch6_12_productaware_real_v1.py |
| 13_product_aware_simulation.py | Product-aware stream, simulations | Supplementary Table S2 | ch6_13_productaware_semisynth_v1.py |
| 13b_product_aware_period.py | Product-aware stream: bias before and after a simulated change (exploratory) | Supplementary Table S2 | ch6_13b_productaware_period_v1.py |
| 14_second_chain_sample.py | Second chain: sample and suitability check | Sections 3.1, 3.3 | ch6_14_favorita_check_v2.py |
| 15_second_chain_concentration.py | Second chain: concentration over time | Section 4.2; Figure 2(b) | ch6_15_favorita_concentration_v1.py |
| 16_second_chain_streaming.py | Second chain: streaming against batch estimates | Section 4.3 | ch6_16_favorita_stream_v1.py |
| 17_second_chain_maintenance.py | Second chain: drift detector and validity gate | Section 4.3; Table 3; Figure 3(b) | ch6_17_favorita_gate_v1.py |
| ccpe_twonode_v1.py | Reference copy of the streaming estimator (used only for an identity check by scripts 05, 07 and 16) | — | ccpe_twonode_v1.py |
| figures/make_figures.py | Draws Figures 1-3 from the logged numbers | Figures 1-3 | jrcs_figs_v3.py |

## Plans

| Plan | Covers scripts | Original name |
|---|---|---|
| plan_1_reconciliation.md | 01-06 | ch6-design-v2.md |
| plan_2_product_groups.md | 07, 08 | ch6-ablationA-prereg.md |
| plan_3_model_maintenance.md | 09, 10 | ch6-ablationB-prereg.md |
| plan_4_targeting.md | 11, 11b | ch6-targeting-prereg.md |
| plan_5_product_aware_stream.md | 12, 13, 13b | ch6-productaware-prereg.md |
| plan_6_second_chain.md | 14-17 | ch6-favorita-prereg.md |

## How to run

Python 3 with numpy, pandas, scipy, scikit-learn, pyarrow and matplotlib. Each script states at its top which input files it needs, how long it takes and how much memory it uses. Change the folder paths at the top of each script to your own. Helper files in `inputs/` keep their original names because the scripts read them by name. Run the scripts in numbered order; each writes a log and a results file, and checks its own key values (PASS/FAIL lines in the log).

## About the plans

Each test's sample, hypotheses and decision rules were written in a dated plan before the test was run. These are internal documents, published here so that the record can be checked; they were not entered on a public registry. Analyses designed after related results had been seen are marked as exploratory in the scripts and in the paper.

## Licence

Code: MIT License (see LICENSE).
