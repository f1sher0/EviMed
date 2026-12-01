from __future__ import annotations

import argparse
import json
import pickle
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Set

import pandas as pd
from tqdm import tqdm


SCHEMAS = {
    "mimic3": {
        "diagnoses": "DIAGNOSES_ICD.csv",
        "procedures": "PROCEDURES_ICD.csv",
        "prescriptions": "PRESCRIPTIONS.csv",
        "subject": "SUBJECT_ID",
        "hadm": "HADM_ID",
        "ndc": "NDC",
        "start": "STARTDATE",
        "code": "ICD9_CODE",
        "version": None,
        "max_input_visits": None,
    },
    "mimic4": {
        "diagnoses": "diagnoses_icd.csv",
        "procedures": "procedures_icd.csv",
        "prescriptions": "prescriptions.csv",
        "subject": "subject_id",
        "hadm": "hadm_id",
        "ndc": "ndc",
        "start": "starttime",
        "code": "icd_code",
        "version": "icd_version",
        "max_input_visits": 20,
    },
}
PREFIX_LENGTHS = (3, 4, 5)


def clean_text(value: object) -> str | None:
    if value is None or pd.isna(value):
        return None
    text = str(value).strip().strip('"')
    if not text or text.lower() in {"nan", "none", "null"}:
        return None
    if text.endswith(".0"):
        text = text[:-2]
    return text


def normalize_ndc(value: object) -> str | None:
    text = clean_text(value)
    if text is None:
        return None
    digits = "".join(character for character in text if character.isdigit())
    if not digits or set(digits) == {"0"} or len(digits) > 11:
        return None
    return digits.zfill(11)


def normalize_code(value: object) -> str | None:
    text = clean_text(value)
    if text is None:
        return None
    return text.upper().replace(".", "").replace(" ", "")


def split_atc(value: object) -> List[str]:
    text = clean_text(value)
    if text is None:
        return []
    return [
        normalized
        for item in re.split(r"[|;,]+", text)
        if (normalized := normalize_code(item))
    ]


def prefixes(code: str) -> List[str]:
    namespace = ""
    raw_code = code
    for candidate in ("ICD10_", "ICD9_"):
        if code.startswith(candidate):
            namespace = candidate
            raw_code = code[len(candidate) :]
            break
    return [
        namespace + raw_code[:length]
        for length in PREFIX_LENGTHS
        if len(raw_code) >= length
    ]


def require_columns(path: Path, required: Iterable[str]) -> None:
    columns = set(pd.read_csv(path, nrows=0).columns)
    missing = set(required).difference(columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")


def load_drug_mapping(path: Path) -> tuple[Dict[str, str], Dict[str, dict]]:
    required = {"NDC", "DrugBankID", "DrugBankName", "ATC5"}
    require_columns(path, required)
    frame = pd.read_csv(path, dtype=str, usecols=sorted(required))
    ndc_to_drug: Dict[str, str] = {}
    drug_records: Dict[str, dict] = {}
    for row in frame.itertuples(index=False):
        ndc = normalize_ndc(row.NDC)
        drugbank_id = clean_text(row.DrugBankID)
        if ndc is None or drugbank_id is None:
            continue
        record = drug_records.setdefault(
            drugbank_id,
            {
                "drugbank_id": drugbank_id,
                "name": clean_text(row.DrugBankName) or drugbank_id,
                "atc5": set(),
            },
        )
        record["atc5"].update(split_atc(row.ATC5))
        ndc_to_drug.setdefault(ndc, drugbank_id)
    for record in drug_records.values():
        record["atc5"] = sorted(record["atc5"])
    return ndc_to_drug, drug_records


def load_prescriptions(
    path: Path,
    schema: dict,
    ndc_to_drug: Dict[str, str],
    chunksize: int,
) -> tuple[Dict[str, Set[str]], Dict[str, str], Dict[str, str]]:
    columns = [
        schema["subject"],
        schema["hadm"],
        schema["ndc"],
        schema["start"],
    ]
    require_columns(path, columns)
    visit_drugs: Dict[str, Set[str]] = defaultdict(set)
    visit_subject: Dict[str, str] = {}
    visit_time: Dict[str, str] = {}
    reader = pd.read_csv(path, dtype=str, usecols=columns, chunksize=chunksize)
    for chunk in tqdm(reader, desc="prescriptions"):
        for row in chunk[columns].itertuples(index=False, name=None):
            subject, hadm, ndc_value, start = row
            subject_id = clean_text(subject)
            hadm_id = clean_text(hadm)
            ndc = normalize_ndc(ndc_value)
            drug = ndc_to_drug.get(ndc) if ndc else None
            if subject_id is None or hadm_id is None or drug is None:
                continue
            visit_subject[hadm_id] = subject_id
            visit_drugs[hadm_id].add(drug)
            time = clean_text(start)
            if time is not None and (
                hadm_id not in visit_time or time < visit_time[hadm_id]
            ):
                visit_time[hadm_id] = time
    return visit_drugs, visit_subject, visit_time


def load_codes(
    path: Path,
    schema: dict,
    target_visits: Set[str],
) -> Dict[str, Set[str]]:
    columns = [schema["hadm"], schema["code"]]
    if schema["version"] is not None:
        columns.append(schema["version"])
    require_columns(path, columns)
    visit_codes: Dict[str, Set[str]] = defaultdict(set)
    reader = pd.read_csv(path, dtype=str, usecols=columns, chunksize=200_000)
    for chunk in tqdm(reader, desc=path.name):
        for row in chunk[columns].itertuples(index=False, name=None):
            hadm_id = clean_text(row[0])
            if hadm_id is None or hadm_id not in target_visits:
                continue
            code = normalize_code(row[1])
            if code is None:
                continue
            if schema["version"] is not None:
                version = clean_text(row[2])
                if version not in {"9", "10"}:
                    raise ValueError(f"Unexpected ICD version '{version}' in {path}")
                code = f"ICD{version}_{code}"
            else:
                code = f"ICD9_{code}"
            visit_codes[hadm_id].add(code)
    return visit_codes


def build_vocab(tokens: Iterable[str]) -> Dict[str, int]:
    return {
        token: index + 1
        for index, token in enumerate(sorted(set(tokens)))
    }


def build_path_vocabs(
    codes_by_visit: Dict[str, Set[str]],
    eligible_visits: Iterable[str],
) -> List[Dict[str, int]]:
    layer_tokens = [set() for _ in PREFIX_LENGTHS]
    for hadm_id in eligible_visits:
        for code in codes_by_visit[hadm_id]:
            for layer, token in enumerate(prefixes(code)):
                layer_tokens[layer].add(token)
    return [build_vocab(tokens) for tokens in layer_tokens]


def encode_codes(
    codes: Iterable[str],
    vocabs: List[Dict[str, int]],
) -> List[List[int]]:
    encoded = []
    for code in sorted(codes):
        path = prefixes(code)
        if not path:
            continue
        encoded.append(
            [
                vocabs[layer][path[layer]] if layer < len(path) else 0
                for layer in range(len(PREFIX_LENGTHS))
            ]
        )
    return encoded


def patient_split(num_patients: int, seed: int) -> Dict[str, List[int]]:
    indices = list(range(num_patients))
    random.Random(seed).shuffle(indices)
    train_end = int(0.8 * num_patients)
    val_end = train_end + int(0.1 * num_patients)
    return {
        "train": indices[:train_end],
        "val": indices[train_end:val_end],
        "test": indices[val_end:],
    }


def preprocess(
    dataset: str,
    raw_dir: Path,
    mapping_path: Path,
    output_path: Path,
    seed: int,
    chunksize: int,
) -> dict:
    schema = SCHEMAS[dataset]
    diagnoses_path = raw_dir / schema["diagnoses"]
    procedures_path = raw_dir / schema["procedures"]
    prescriptions_path = raw_dir / schema["prescriptions"]
    for path in (
        diagnoses_path,
        procedures_path,
        prescriptions_path,
        mapping_path,
    ):
        if not path.is_file():
            raise FileNotFoundError(path)

    ndc_to_drug, mapping_records = load_drug_mapping(mapping_path)
    visit_drugs, visit_subject, visit_time = load_prescriptions(
        prescriptions_path, schema, ndc_to_drug, chunksize
    )
    target_visits = set(visit_drugs)
    if not target_visits:
        raise ValueError("No prescriptions mapped to medications. Check prescription NDCs and the mapping file.")
    diagnoses = load_codes(diagnoses_path, schema, target_visits)
    procedures = load_codes(procedures_path, schema, target_visits)

    eligible = sorted(
        hadm_id
        for hadm_id, drugs in visit_drugs.items()
        if diagnoses[hadm_id]
        and any(mapping_records[drug]["atc5"] for drug in drugs)
    )
    observed_drugs = sorted(
        {
            drug
            for hadm_id in eligible
            for drug in visit_drugs[hadm_id]
            if mapping_records[drug]["atc5"]
        }
    )
    drug_to_id = {
        drugbank_id: index
        for index, drugbank_id in enumerate(observed_drugs)
    }
    diag_vocabs = build_path_vocabs(diagnoses, eligible)
    proc_vocabs = build_path_vocabs(procedures, eligible)

    visits_by_patient: Dict[str, List[str]] = defaultdict(list)
    for hadm_id in eligible:
        visits_by_patient[visit_subject[hadm_id]].append(hadm_id)

    patients = []
    for subject_id in sorted(visits_by_patient):
        visits = []
        ordered = sorted(
            visits_by_patient[subject_id],
            key=lambda hadm_id: (visit_time.get(hadm_id, ""), hadm_id),
        )
        for hadm_id in ordered:
            med_ids = sorted(
                drug_to_id[drug]
                for drug in visit_drugs[hadm_id]
                if drug in drug_to_id
            )
            diag_paths = encode_codes(diagnoses[hadm_id], diag_vocabs)
            proc_paths = encode_codes(procedures[hadm_id], proc_vocabs)
            if diag_paths and med_ids:
                visits.append(
                    {
                        "hadm_id": hadm_id,
                        "time": visit_time.get(hadm_id),
                        "diag_paths": diag_paths,
                        "proc_paths": proc_paths,
                        "med_ids": med_ids,
                    }
                )
        if visits:
            patients.append({"subject_id": subject_id, "visits": visits})

    if not patients:
        raise ValueError("No eligible visits with encoded diagnoses and ATC-mapped medications.")

    drug_records = []
    for drugbank_id, index in drug_to_id.items():
        record = mapping_records[drugbank_id]
        drug_records.append(
            {
                "id": index,
                "drugbank_id": drugbank_id,
                "name": record["name"],
                "atc5": record["atc5"],
            }
        )
    splits = patient_split(len(patients), seed)
    metadata = {
        "dataset": dataset,
        "num_patients": len(patients),
        "num_visits": sum(len(patient["visits"]) for patient in patients),
        "num_drugs": len(drug_records),
        "diag_vocab_sizes": [len(vocab) + 1 for vocab in diag_vocabs],
        "proc_vocab_sizes": [len(vocab) + 1 for vocab in proc_vocabs],
        "icd_prefix_lengths": list(PREFIX_LENGTHS),
        "max_input_visits": schema["max_input_visits"],
        "split_patient_counts": {
            split: len(indices) for split, indices in splits.items()
        },
        "split_visit_counts": {
            split: sum(len(patients[index]["visits"]) for index in indices)
            for split, indices in splits.items()
        },
    }
    payload = {
        "patients": patients,
        "splits": splits,
        "drug_records": drug_records,
        "metadata": metadata,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as handle:
        pickle.dump(payload, handle)
    with output_path.with_suffix(".metadata.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(metadata, handle, indent=2)
    with output_path.with_suffix(".vocabs.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(
            {
                "drug_to_id": drug_to_id,
                "diagnosis": diag_vocabs,
                "procedure": proc_vocabs,
            },
            handle,
            indent=2,
        )
    return metadata


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Strict MIMIC preprocessing for EviMed."
    )
    parser.add_argument("--dataset", required=True, choices=sorted(SCHEMAS))
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--mapping", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--chunksize", type=int, default=200_000)
    args = parser.parse_args()
    metadata = preprocess(
        dataset=args.dataset,
        raw_dir=args.raw_dir,
        mapping_path=args.mapping,
        output_path=args.out,
        seed=args.seed,
        chunksize=args.chunksize,
    )
    print(json.dumps(metadata, indent=2))
    return 0
