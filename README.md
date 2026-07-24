# EviMed

Anonymous implementation of **EviMed**, an evidence-grounded medication
recommendation model for longitudinal electronic health records.

## Repository layout

```text
data/
  auxiliary/             NDC--DrugBank--ATC mapping and DDI pairs
  raw/mimic3/            Licensed MIMIC-III source tables
  raw/mimic4/            Licensed MIMIC-IV source tables
  processed/mimic3/      Generated MIMIC-III model input
  processed/mimic4/      Generated MIMIC-IV model input
scripts/preprocess.py     Data preprocessing entry point
scripts/train.py          Training entry point with fixed paper settings
scripts/evaluate.py       Checkpoint evaluation entry point
src/evimed/               Model, objectives, data loader, and metrics
```

## Environment

Python 3.9 or later is required:

```bash
pip install -e .
```

Dependency versions are specified in `pyproject.toml` and
`requirements.txt`.

## Data preparation

### Data sources

MIMIC data are not redistributed. Researchers must obtain credentialed access
from PhysioNet and comply with the corresponding data-use agreement.

For MIMIC-III v1.4, place the following files in `data/raw/mimic3/`:

```text
DIAGNOSES_ICD.csv
PROCEDURES_ICD.csv
PRESCRIPTIONS.csv
```

For MIMIC-IV v3.1, place the following files from the `hosp` module in
`data/raw/mimic4/`:

```text
diagnoses_icd.csv
procedures_icd.csv
prescriptions.csv
```

The repository includes two experiment-supporting files under
`data/auxiliary/`:

```text
ndc_in_rxcui_drugbank_atc5_complete.csv
drugbank_ddi_highrisk.csv
```

The first file maps normalized NDCs to DrugBank compounds and level-5 ATC
codes. It contains the columns `NDC`, `DrugBankID`, `DrugBankName`, and
`ATC5`; multiple ATC codes are separated by `|`. The second is an undirected
DrugBank interaction edge list containing `DrugBankID_1` and
`DrugBankID_2`.

### Preprocessing protocol

Prescription NDC values are stripped of punctuation and normalized to
zero-padded 11-digit codes. They are then mapped to DrugBank identifiers;
medications without a valid DrugBank mapping or ATC code are excluded.
Duplicate prescriptions within one admission are collapsed into a medication
set.

Diagnosis and procedure codes are normalized by removing punctuation and
spaces. MIMIC-III codes are assigned to the ICD-9 namespace, while MIMIC-IV
codes preserve their recorded ICD-9 or ICD-10 version. Each code is represented
by hierarchical prefixes of lengths 3, 4, and 5, with separate diagnosis and
procedure vocabularies.

Admissions without a mapped medication or diagnosis are removed. Remaining
admissions are ordered for each patient using the earliest mapped prescription
start time. Patients are deterministically split into training, validation,
and test sets at an 8:1:1 ratio using seed 2026. MIMIC-IV inputs retain at
most the latest 20 visits, while MIMIC-III uses the complete available history.

Run preprocessing as follows.

MIMIC-IV:

```bash
python scripts/preprocess.py \
  --dataset mimic4 \
  --raw-dir data/raw/mimic4 \
  --mapping data/auxiliary/ndc_in_rxcui_drugbank_atc5_complete.csv \
  --out data/processed/mimic4/evimed.pkl
```

MIMIC-III:

```bash
python scripts/preprocess.py \
  --dataset mimic3 \
  --raw-dir data/raw/mimic3 \
  --mapping data/auxiliary/ndc_in_rxcui_drugbank_atc5_complete.csv \
  --out data/processed/mimic3/evimed.pkl
```

Each command produces the model input pickle together with
`.metadata.json` and `.vocabs.json` files. The pickle contains:

```text
patients      longitudinal diagnosis, procedure, and medication records
splits        patient indices for the train, validation, and test sets
drug_records  ordered DrugBank vocabulary with medication metadata
metadata      vocabulary sizes and preprocessing statistics
```

## Training

MIMIC-IV:

```bash
python scripts/train.py \
  --dataset mimic4 \
  --processed data/processed/mimic4/evimed.pkl \
  --ddi data/auxiliary/drugbank_ddi_highrisk.csv \
  --output-dir outputs/mimic4 \
  --device cuda
```

MIMIC-III:

```bash
python scripts/train.py \
  --dataset mimic3 \
  --processed data/processed/mimic3/evimed.pkl \
  --ddi data/auxiliary/drugbank_ddi_highrisk.csv \
  --output-dir outputs/mimic3 \
  --device cuda
```

Use `--device auto` to select CUDA when available and CPU otherwise. The
default seed is 2026 and can be changed with `--seed` for repeated runs.
Training selects the medication threshold on the validation set by Jaccard
score and saves the best checkpoint as `best.pt`.

## Evaluation

The checkpoint stores the complete paper settings, preprocessing metadata,
and validation-selected threshold.

```bash
python scripts/evaluate.py \
  --checkpoint outputs/mimic4/best.pt \
  --split test \
  --device cuda
```

Evaluation reports Jaccard, F1, precision, recall, PR-AUC, DDI rate, and the
average number of recommended medications. 

