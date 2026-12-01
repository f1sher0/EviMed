# EviMed

EviMed recommends medications from longitudinal electronic health records. For each candidate medication, it selects evidence from the patient's diagnoses, procedures, and prior medications. This repository provides the model and the preprocessing, training, and evaluation code for MIMIC-III and MIMIC-IV.

## Installation

From the repository root, install EviMed using Python 3.9 or later. Package dependencies are declared in [pyproject.toml](pyproject.toml).

```sh
python -m pip install -e .
```

## Data preparation

Obtain the credentialed MIMIC source tables from PhysioNet under the applicable data use agreement. Place the uncompressed CSV files in the directories below.

| Dataset | Directory | Required files |
| --- | --- | --- |
| MIMIC-III v1.4 | `data/raw/mimic3/` | `DIAGNOSES_ICD.csv`, `PROCEDURES_ICD.csv`, `PRESCRIPTIONS.csv` |
| MIMIC-IV v3.1, hosp module | `data/raw/mimic4/` | `diagnoses_icd.csv`, `procedures_icd.csv`, `prescriptions.csv` |

Preprocessing uses the NDC mapping in `data/auxiliary/` to identify DrugBank medications with ATC codes. It collapses duplicate medications within an admission, encodes diagnosis and procedure codes using ICD prefixes of lengths 3, 4, and 5, and orders eligible admissions by the earliest mapped prescription start time.

Run the command for your dataset. Each command writes the processed dataset, metadata, and vocabularies to the selected output directory.

```sh
python scripts/preprocess.py --dataset mimic3 --raw-dir data/raw/mimic3 --mapping data/auxiliary/ndc_in_rxcui_drugbank_atc5_complete.csv --out data/processed/mimic3/evimed.pkl
python scripts/preprocess.py --dataset mimic4 --raw-dir data/raw/mimic4 --mapping data/auxiliary/ndc_in_rxcui_drugbank_atc5_complete.csv --out data/processed/mimic4/evimed.pkl
```

Patients are split into training, validation, and test sets in an 8:1:1 ratio with default seed 2026. Each prediction uses diagnoses and procedures through the target visit and medications from earlier visits. MIMIC-IV uses up to 20 visits including the target visit. MIMIC-III uses the full available history.

## Training

Run the matching training command. The DDI file lists interacting DrugBank medication pairs. The default device setting selects CUDA when available and otherwise uses the CPU.

```sh
python scripts/train.py --dataset mimic3 --processed data/processed/mimic3/evimed.pkl --ddi data/auxiliary/drugbank_ddi_highrisk.csv --output-dir outputs/mimic3
python scripts/train.py --dataset mimic4 --processed data/processed/mimic4/evimed.pkl --ddi data/auxiliary/drugbank_ddi_highrisk.csv --output-dir outputs/mimic4
```

Training selects the medication probability threshold by mean validation Jaccard and saves the best model and its threshold together in `best.pt`.

## Evaluation

Evaluate the checkpoint on its held-out test set from the repository root.

```sh
python scripts/evaluate.py --checkpoint outputs/mimic3/best.pt --split test
python scripts/evaluate.py --checkpoint outputs/mimic4/best.pt --split test
```

Evaluation reports Jaccard, F1, precision, recall, PR-AUC, DDI rate, and the mean number of recommended medications per visit. The metrics are printed and saved beside the checkpoint in `best.test.metrics.json`.
