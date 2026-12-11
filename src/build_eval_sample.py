"""Phase 2/3: Build Method-Blinded Evaluation Sheet & Private Answer Key.

Packages generated Spanglish puns from a single file inside `results/generations/`
into a method-blinded, shuffled evaluation CSV (enriched with IPA pronunciations
and dictionary meanings from the Phase 1 dataset) plus a private answer key CSV.

Performs ZERO evaluation—strictly packaging, enriching, shuffling, and blinding.

Examples:
    # Package ALL valid puns from a generation CSV for Vertex AI LLM-as-a-Judge:
    python src/build_eval_sample.py --input generations.csv --all

    # Package a 25-pair (100-item) complete-pair sample:
    python src/build_eval_sample.py --input generations.csv --num-pairs 25 --seed 42
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

try:
    from spanglish_pun_generator import VALID_METHODS
except ImportError:
    from src.spanglish_pun_generator import VALID_METHODS

PROJECT_ROOT = Path(__file__).resolve().parent.parent
GENERATIONS_DIR = PROJECT_ROOT / "results" / "generations"
EVAL_DIR = PROJECT_ROOT / "results" / "eval"
DEFAULT_PAIRS_CSV = PROJECT_ROOT / "data" / "spanglish_pun_pairs_130_clean.csv"
DEFAULT_INPUT = GENERATIONS_DIR / "generations.csv"

BLINDED_COLUMNS = (
    "eval_id",
    "spanish_word",
    "spanish_ipa",
    "spanish_meaning",
    "english_word",
    "english_ipa",
    "english_meaning",
    "generated_pun",
    "pun_success_0_1",
    "funniness_1_5",
    "acceptability_1_5",
    "error_notes",
)

KEY_COLUMNS = (
    "eval_id",
    "pair_id",
    "method",
    "spanish_word",
    "english_word",
    "context_word",
    "model",
    "temperature",
    "thinking_level",
    "prompt_version",
    "contains_pw",
)


def resolve_generation_input(input_arg: str | Path) -> Path:
    """Resolve either an explicit path or a bare filename under results/generations/."""
    candidate = Path(input_arg)
    if candidate.exists():
        return candidate
    in_gen_dir = GENERATIONS_DIR / candidate.name
    if in_gen_dir.exists():
        return in_gen_dir
    raise FileNotFoundError(
        f"Generation output file not found at '{candidate}' or '{in_gen_dir}'."
    )


def default_eval_paths(input_path: Path, eval_dir: Path = EVAL_DIR) -> tuple[Path, Path]:
    """Return namespaced (blinded_csv, key_csv) paths derived from the input file stem."""
    stem = input_path.stem
    return eval_dir / f"{stem}_blinded.csv", eval_dir / f"{stem}_key.csv"


def load_pair_metadata(pairs_csv: Path | None = DEFAULT_PAIRS_CSV) -> dict[int, dict[str, str]]:
    """Load IPA pronunciations and dictionary meanings indexed by pair_id."""
    if pairs_csv is None or not pairs_csv.exists():
        return {}
    meta: dict[int, dict[str, str]] = {}
    with pairs_csv.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            raw_pid = str(row.get("pair_id", "")).strip()
            if not raw_pid:
                continue
            meta[int(raw_pid)] = {
                "spanish_ipa": str(row.get("spanish_ipa", "")).strip(),
                "spanish_meaning": str(row.get("spanish_meaning", "")).strip(),
                "english_ipa": str(row.get("english_ipa", "")).strip(),
                "english_meaning": str(row.get("english_meaning", "")).strip(),
                "context_word": str(row.get("context_word", "")).strip(),
            }
    return meta


def load_generations(input_path: Path) -> list[dict[str, Any]]:
    """Load Phase 2 generation records from either a flat CSV or JSONL file."""
    resolved = resolve_generation_input(input_path)

    records: list[dict[str, Any]] = []
    if resolved.suffix.lower() == ".jsonl":
        with resolved.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        # Deduplicate keeping latest per (pair_id, method)
        latest: dict[tuple[int, str], dict[str, Any]] = {}
        for rec in records:
            latest[(int(rec["pair_id"]), str(rec["method"]))] = rec
        return list(latest.values())

    with resolved.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            records.append(dict(row))
    return records


def build_blinded_sample(
        records: list[dict[str, Any]],
        blinded_csv: Path,
        key_csv: Path,
        num_pairs: int = 25,
        seed: int = 42,
        include_all: bool = False,
        pairs_csv: Path | None = DEFAULT_PAIRS_CSV,
        required_methods: tuple[str, ...] = VALID_METHODS,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Package valid generated puns into a blinded shuffled CSV + private answer key.

    When `include_all=True`, packages EVERY valid, error-free record from `records`.
    When `include_all=False`, samples `num_pairs` complete pairs (all 4 methods present).
    """
    pair_meta = load_pair_metadata(pairs_csv)

    # Filter to valid, error-free records with non-empty generated puns
    valid_records: list[dict[str, Any]] = []
    by_pair: dict[int, dict[str, dict[str, Any]]] = defaultdict(dict)
    for rec in records:
        method = str(rec.get("method", "")).strip()
        error = str(rec.get("error", "")).strip()
        pun = str(rec.get("generated_pun", "")).strip()
        if method in required_methods and not error and pun:
            pid = int(rec["pair_id"])
            by_pair[pid][method] = rec
            valid_records.append(rec)

    rng = random.Random(seed)
    if include_all:
        if not valid_records:
            raise ValueError("No valid, error-free generation records found to package.")
        # Deterministic ordering before shuffling for reproducibility across runs
        method_rank = {m: idx for idx, m in enumerate(required_methods)}
        items = sorted(
            valid_records,
            key=lambda r: (int(r["pair_id"]), method_rank.get(str(r["method"]), 999)),
        )
    else:
        complete_pair_ids = sorted(
            pid for pid, m_map in by_pair.items() if all(m in m_map for m in required_methods)
        )
        if len(complete_pair_ids) < num_pairs:
            raise ValueError(
                f"Requested {num_pairs} complete pairs, but only {len(complete_pair_ids)} "
                f"error-free pairs have all {len(required_methods)} methods present."
            )
        sampled_pair_ids = rng.sample(complete_pair_ids, k=num_pairs)
        items = [
            by_pair[pid][method] for pid in sampled_pair_ids for method in required_methods
        ]

    rng.shuffle(items)

    pad_width = max(3, len(str(len(items))))
    blinded_rows: list[dict[str, Any]] = []
    key_rows: list[dict[str, Any]] = []

    for idx, rec in enumerate(items, start=1):
        eval_id = f"E{idx:0{pad_width}d}"
        pid = int(rec["pair_id"])
        meta = pair_meta.get(pid, {})

        blinded_rows.append(
            {
                "eval_id": eval_id,
                "spanish_word": str(rec.get("spanish_word", "")).strip(),
                "spanish_ipa": str(rec.get("spanish_ipa", "") or meta.get("spanish_ipa", "")).strip(),
                "spanish_meaning": str(rec.get("spanish_meaning", "") or meta.get("spanish_meaning", "")).strip(),
                "english_word": str(rec.get("english_word", "")).strip(),
                "english_ipa": str(rec.get("english_ipa", "") or meta.get("english_ipa", "")).strip(),
                "english_meaning": str(rec.get("english_meaning", "") or meta.get("english_meaning", "")).strip(),
                "generated_pun": str(rec.get("generated_pun", "")).strip(),
                "pun_success_0_1": "",
                "funniness_1_5": "",
                "acceptability_1_5": "",
                "error_notes": "",
            }
        )
        key_rows.append(
            {
                "eval_id": eval_id,
                "pair_id": pid,
                "method": str(rec.get("method", "")).strip(),
                "spanish_word": str(rec.get("spanish_word", "")).strip(),
                "english_word": str(rec.get("english_word", "")).strip(),
                "context_word": str(rec.get("context_word", "") or meta.get("context_word", "")).strip(),
                "model": str(rec.get("model", "")).strip(),
                "temperature": str(rec.get("temperature", "")).strip(),
                "thinking_level": str(rec.get("thinking_level", "")).strip(),
                "prompt_version": str(rec.get("prompt_version", "")).strip(),
                "contains_pw": str(rec.get("contains_pw", "")).strip(),
            }
        )

    blinded_csv.parent.mkdir(parents=True, exist_ok=True)
    with blinded_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=BLINDED_COLUMNS)
        writer.writeheader()
        writer.writerows(blinded_rows)

    key_csv.parent.mkdir(parents=True, exist_ok=True)
    with key_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=KEY_COLUMNS)
        writer.writeheader()
        writer.writerows(key_rows)

    return blinded_rows, key_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a method-blinded evaluation CSV + private answer key from a generation file."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help="Path or filename inside results/generations/ (e.g., generations.csv).",
    )
    parser.add_argument(
        "--pairs-csv",
        type=Path,
        default=DEFAULT_PAIRS_CSV,
        help="Phase 1 pairs CSV for enriching IPA pronunciations and meanings.",
    )
    parser.add_argument(
        "--blinded-output",
        type=Path,
        default=None,
        help="Output path for blinded CSV (defaults to results/eval/<input_stem>_blinded.csv).",
    )
    parser.add_argument(
        "--key-output",
        type=Path,
        default=None,
        help="Output path for private key CSV (defaults to results/eval/<input_stem>_key.csv).",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Include ALL valid error-free generated puns in the input file (for full LLM batch eval).",
    )
    parser.add_argument(
        "--num-pairs",
        type=int,
        default=25,
        help="Number of complete pairs to sample when --all is not set (default: 25 -> 100 items).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible sampling and shuffling (default: 42).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = resolve_generation_input(args.input)
    default_blinded, default_key = default_eval_paths(input_path)
    blinded_output = args.blinded_output or default_blinded
    key_output = args.key_output or default_key

    records = load_generations(input_path)
    blinded_rows, key_rows = build_blinded_sample(
        records=records,
        blinded_csv=blinded_output,
        key_csv=key_output,
        num_pairs=args.num_pairs,
        seed=args.seed,
        include_all=args.all,
        pairs_csv=args.pairs_csv,
    )

    method_counts = Counter(r["method"] for r in key_rows)
    unique_pairs = len({r["pair_id"] for r in key_rows})
    mode_label = "ALL valid puns" if args.all else f"{args.num_pairs}-pair sample"
    print(
        f"Created blinded evaluation set ({mode_label}) from {input_path.name}: "
        f"{len(blinded_rows)} items ({unique_pairs} pairs, seed={args.seed})"
    )
    print("Method balance:", dict(sorted(method_counts.items())))
    print(f"Blinded sheet: {blinded_output}")
    print(f"Private key:   {key_output}")


if __name__ == "__main__":
    main()
