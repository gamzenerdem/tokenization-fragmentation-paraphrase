# Tokenization Fragmentation and Adversarial Paraphrase Errors in English, Bangla and Turkish

Code for our COSC 524 final project (Gamze Nur Erdem and Mahbuba Siddiqua Jyoti, University of Tennessee, Knoxville).

We translate 5,000 English PAWS-X pairs into Bangla and Turkish, audit and validate the translations, measure how the tokenizers of Qwen2.5-7B-Instruct and Aya-23-8B fragment each language, and evaluate both models zero-shot on paraphrase identification.

## Folder structure

```
cosc524-project/
├── README.md
├── COSC524_Final_report.pdf  # The final report
├── PAWS_X_translation_progress.csv  # Translated dataset (output of notebook 00)
├── code/
│   ├── 00_Dataset_Translation.ipynb      # English PAWS-X -> Bangla and Turkish with NLLB-200
│   ├── 01_Dataset_Audit.ipynb            # Structural checks, collapsed negatives, cleaning
│   ├── 02_Translation_Validation.ipynb   # LaBSE similarity and human rating sheet
│   ├── 03_Tokenization_Analysis.ipynb    # Fertility, tokens per pair, single-token rate
│   ├── 04_Qwen_Evaluation.ipynb          # Zero-shot evaluation of Qwen2.5-7B-Instruct
│   ├── 05_Aya_Evaluation.ipynb           # Zero-shot evaluation of Aya-23-8B
│   ├── 06_Statistical_Analysis.ipynb     # Metrics, bootstrap CIs, McNemar tests, regression
│   ├── 07_Error_Analysis.ipynb           # False positives/negatives, automatic error flags
│   └── 08_Paper_Figures_Tables.ipynb     # Figures and LaTeX tables for the report
├── dataset_audit/    # Early audit outputs
└── outputs/          # All files written by notebooks 01-08
    ├── figures/
    └── tables/
```

## Setup

All notebooks were run in Google Colab with the project folder stored on Google Drive.

1. Upload this folder to Google Drive.
2. In each notebook, change the project path near the top to your own folder. Ours is:
   `/content/drive/MyDrive/UTK Journey /Fall 2026/COSC 524/Cross-lingual adversarial paraphrase /`
   The notebooks expect `PAWS_X_translation_progress.csv` and the `outputs/` folder directly inside that project folder. The notebooks themselves can sit in `code/` or anywhere else.
3. Each notebook installs what it needs in its first cell:

| Notebook | Packages |
|---|---|
| 01 | `datasets` |
| 02 | `sentence-transformers` |
| 03 | `transformers`, `huggingface_hub`, `sentencepiece` |
| 04, 05 | `transformers`, `accelerate`, `bitsandbytes` |
| 00, 06, 07, 08 | Colab defaults (`pandas`, `numpy`, `scipy`, `statsmodels`, `matplotlib`, `seaborn`) |

**Hardware.** Notebooks 00, 04 and 05 need a GPU. We used one NVIDIA T4 (free Colab tier). The others run on CPU.

**Model access.** Notebooks 03–05 download models from Hugging Face. Aya-23-8B is a gated model, so accept its license on Hugging Face and log in with a token (`huggingface_hub.login()`) before running notebooks 03 and 05.

Exact library versions and generation settings for each model run are saved in `outputs/generation_settings_qwen.json` and `outputs/generation_settings_aya.json`.

## How to run

Run the notebooks in order. Each one reads the outputs of the earlier ones.

| Step | Notebook | Reads | Writes (in `outputs/`) |
|---|---|---|---|
| 0 | `00_Dataset_Translation` | PAWS-X English train split | `PAWS_X_translation_progress.csv` (project folder) |
| 1 | `01_Dataset_Audit` | `PAWS_X_translation_progress.csv` | `dataset_clean.csv`, `dataset_audited.csv`, `audit_report.json`, `cleaning_log.csv` |
| 2 | `02_Translation_Validation` | `dataset_audited.csv` | `dataset_validated.csv`, `translation_auto_flags.csv`, `translation_annotation_sheet.csv` |
| 3 | `03_Tokenization_Analysis` | `dataset_validated.csv` | `tokenization_long.csv`, `tokenization_summary.csv` |
| 4 | `04_Qwen_Evaluation` | `dataset_validated.csv` | `predictions_qwen[_smoke].csv`, `generation_settings_qwen.json` |
| 5 | `05_Aya_Evaluation` | `dataset_validated.csv` | `predictions_aya[_smoke].csv`, `generation_settings_aya.json` |
| 6 | `06_Statistical_Analysis` | predictions, tokenization files | `analysis_table.csv`, `performance_summary.csv`, `pairwise_tests.csv`, `confusion_matrices.csv`, regression files |
| 7 | `07_Error_Analysis` | `analysis_table.csv`, `dataset_validated.csv` | `error_flags.csv`, `error_rate_by_flag.csv`, `error_annotation_sheet.csv` |
| 8 | `08_Paper_Figures_Tables` | outputs of 03, 06, 07 | `figures/`, `tables/` |

Notebook 00 is slow (5,000 pairs × 2 languages). If you only want to reproduce the analysis, start from notebook 01 with the provided `PAWS_X_translation_progress.csv`.

## Reproducing the results in the report

The report uses a **pilot run** of the model evaluation (20 examples per language, the same examples for both models and all three languages). To reproduce it:

1. Run notebooks 01–03 as they are. These use the full dataset of 4,981 pairs.
2. In notebooks 04 and 05, keep `SMOKE_TEST = True`. Predictions are saved to `predictions_qwen_smoke.csv` and `predictions_aya_smoke.csv`.
3. In notebook 06, keep `SUFFIX = "_smoke"`. The regression is skipped in this mode because the sample is too small.
4. Run notebooks 07 and 08.

Where each result in the report comes from:

| Report item | Source |
|---|---|
| Table 1 (identical pairs, LaBSE) | Notebooks 01 and 02 (`audit_report.json`, `translation_auto_flags.csv`) |
| Table 2 and Figure 1 (tokenization) | Notebook 03 (`tokenization_summary.csv`), `figures/fig2_fragmentation.pdf` |
| Table 3 and Figure 2 (pilot results) | Notebook 06 (`performance_summary_smoke.csv`), `figures/fig6_prediction_bias.pdf` |
| McNemar tests | Notebook 06 (`pairwise_tests_smoke.csv`) |
| Error analysis | Notebook 07 (`error_annotation_sheet.csv`, `error_rate_by_flag.csv`) |

All random steps use `SEED = 42`.

## Full run

To evaluate all 4,981 pairs (14,943 prompts per model), set `SMOKE_TEST = False` in notebooks 04 and 05 and re-run from the configuration cell down. Both notebooks save after every batch and skip pairs that are already done, so a run can be resumed after a Colab disconnect. Then set `SUFFIX = ""` in notebook 06 and re-run notebooks 06–08. This also fits the logistic regression described in the report.
