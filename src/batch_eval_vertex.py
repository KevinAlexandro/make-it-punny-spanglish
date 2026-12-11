"""Vertex AI Batch Prediction LLM-as-a-Judge Pipeline for Spanglish Puns.

Evaluates generated Spanglish puns from ONE CSV file inside `results/generations/`
at a time using `gemini-4-hydrogen` (`thinkingLevel: "MEDIUM"`) on GCP Vertex AI
Batch Prediction.

Zero cross-contamination design:
- Each line in the Vertex AI Batch input JSONL is an independent, stateless
  `GenerateContentRequest` containing exactly ONE pun.
- Each prompt is strictly blinded (excludes `method`, `model`, `context_word`,
  and sibling puns from the same pair) while providing IPA pronunciations and
  dictionary meanings for Pw and Aw.
- Authoritative `eval_id` correlation is enforced via the echoed request payload
  and cross-checked against the structured JSON response.

Examples:
    python src/batch_eval_vertex.py prepare --file generations.csv
    python src/batch_eval_vertex.py submit --file generations.csv
    python src/batch_eval_vertex.py status --file generations.csv
    python src/batch_eval_vertex.py collect --file generations.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    from build_eval_sample import (
        DEFAULT_PAIRS_CSV,
        EVAL_DIR,
        PROJECT_ROOT,
        build_blinded_sample,
        default_eval_paths,
        load_generations,
        resolve_generation_input,
    )
    from spanglish_pun_generator import THINK_LEVELS, VALID_METHODS
except ImportError:
    from src.build_eval_sample import (
        DEFAULT_PAIRS_CSV,
        EVAL_DIR,
        PROJECT_ROOT,
        build_blinded_sample,
        default_eval_paths,
        load_generations,
        resolve_generation_input,
    )
    from src.spanglish_pun_generator import THINK_LEVELS, VALID_METHODS

DEFAULT_JUDGE_PROMPT = PROJECT_ROOT / "prompts" / "judge_prompt.json"
DEFAULT_PROJECT = "make-it-puny"
DEFAULT_LOCATION = "global"
DEFAULT_BUCKET = "make-it-puny-batch-eval"
DEFAULT_BUCKET_LOCATION = "US"
DEFAULT_JUDGE_MODEL = "gemini-4-hydrogen"
DEFAULT_THINKING_LEVEL = "MEDIUM"
DEFAULT_MAX_OUTPUT_TOKENS = 4096

EVAL_ID_RE = re.compile(r"Eval ID:\s*(E\d+)")

SCORED_COLUMNS = (
    "eval_id",
    "pair_id",
    "method",
    "model",
    "temperature",
    "thinking_level",
    "prompt_version",
    "contains_pw",
    "spanish_word",
    "spanish_ipa",
    "spanish_meaning",
    "english_word",
    "english_ipa",
    "english_meaning",
    "context_word",
    "generated_pun",
    "pun_success_0_1",
    "funniness_1_5",
    "acceptability_1_5",
    "error_category",
    "error_notes",
    "judge_model",
    "judge_thinking_level",
    "judge_prompt_version",
    "judge_thoughts_tokens",
    "judge_output_tokens",
    "judge_error",
)


def normalize_thinking_level(level: str) -> str:
    cleaned = level.strip()
    if cleaned.lower() in THINK_LEVELS:
        return THINK_LEVELS[cleaned.lower()]
    if cleaned.upper() in THINK_LEVELS.values():
        return cleaned.upper()
    raise ValueError(
        f"Invalid thinking level '{level}'. Expected one of {list(THINK_LEVELS)} "
        f"or {list(THINK_LEVELS.values())}."
    )


def load_judge_prompt(path: Path = DEFAULT_JUDGE_PROMPT) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Judge prompt config not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def build_response_schema(error_categories: list[str]) -> dict[str, Any]:
    return {
        "type": "OBJECT",
        "properties": {
            "eval_id": {"type": "STRING"},
            "pun_success_0_1": {"type": "INTEGER", "minimum": 0, "maximum": 1},
            "funniness_1_5": {"type": "INTEGER", "minimum": 1, "maximum": 5},
            "acceptability_1_5": {"type": "INTEGER", "minimum": 1, "maximum": 5},
            "error_category": {"type": "STRING", "enum": error_categories},
            "error_notes": {"type": "STRING"},
        },
        "required": [
            "eval_id",
            "pun_success_0_1",
            "funniness_1_5",
            "acceptability_1_5",
            "error_category",
            "error_notes",
        ],
    }


def artifact_paths_for_file(file_arg: str | Path, eval_dir: Path = EVAL_DIR) -> dict[str, Path]:
    input_path = resolve_generation_input(file_arg)
    stem = input_path.stem
    blinded_csv, key_csv = default_eval_paths(input_path, eval_dir=eval_dir)
    return {
        "input_path": input_path,
        "stem": Path(stem),
        "blinded_csv": blinded_csv,
        "key_csv": key_csv,
        "batch_jsonl": eval_dir / f"{stem}_vertex_batch_input.jsonl",
        "job_json": eval_dir / f"{stem}_batch_job.json",
        "predictions_dir": eval_dir / f"{stem}_raw_predictions",
        "scored_csv": eval_dir / f"{stem}_hydrogen_scored.csv",
    }


def _clean_meaning(raw: str, max_chars: int = 120) -> str:
    return str(raw).strip()[:max_chars]


def build_single_pun_request(
        row: dict[str, str],
        judge_cfg: dict[str, Any],
        thinking_level: str,
        max_output_tokens: int,
) -> dict[str, Any]:
    """Construct an isolated single-pun Vertex AI Batch GenerateContentRequest."""
    user_text = judge_cfg["user_template"].format(
        eval_id=row["eval_id"].strip(),
        spanish_word=row["spanish_word"].strip(),
        spanish_ipa=row.get("spanish_ipa", "").strip(),
        spanish_meaning=_clean_meaning(row.get("spanish_meaning", "")),
        english_word=row["english_word"].strip(),
        english_ipa=row.get("english_ipa", "").strip(),
        english_meaning=_clean_meaning(row.get("english_meaning", "")),
        generated_pun=row["generated_pun"].strip(),
    )
    user_text = re.sub(r" {2,}", " ", user_text)

    return {
        "request": {
            "systemInstruction": {
                "parts": [{"text": judge_cfg["system_instruction"]}],
            },
            "contents": [
                {
                    "role": "user",
                    "parts": [{"text": user_text}],
                }
            ],
            "generationConfig": {
                "maxOutputTokens": max_output_tokens,
                "thinkingConfig": {
                    "thinkingLevel": thinking_level,
                },
                "responseMimeType": "application/json",
                "responseSchema": build_response_schema(judge_cfg["error_categories"]),
            },
        }
    }


def verify_batch_jsonl_isolation(batch_jsonl: Path, expected_count: int) -> None:
    """Assert zero cross-contamination: 1 unique eval_id per line and no method/model leaks."""
    seen_ids: set[str] = set()
    forbidden_tokens = (
        "contextually_aligned",
        "question_answer",
        "subject_masked",
        "gemini-3.5-flash-lite",
        "gemini-3.8-flash",
    )

    lines = [l for l in batch_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    if len(lines) != expected_count:
        raise AssertionError(f"Expected {expected_count} JSONL lines, found {len(lines)}.")

    for idx, raw_line in enumerate(lines, start=1):
        payload = json.loads(raw_line)
        if list(payload.keys()) != ["request"]:
            raise AssertionError(f"Line {idx}: top-level keys must be ['request'], got {list(payload.keys())}")
        contents = payload["request"]["contents"]
        if len(contents) != 1:
            raise AssertionError(f"Line {idx}: expected exactly 1 content turn, got {len(contents)}")
        user_text = contents[0]["parts"][0]["text"]
        matches = EVAL_ID_RE.findall(user_text)
        if len(matches) != 1:
            raise AssertionError(f"Line {idx}: expected exactly 1 Eval ID in prompt, found {matches}")
        eid = matches[0]
        if eid in seen_ids:
            raise AssertionError(f"Duplicate Eval ID '{eid}' found at line {idx}.")
        seen_ids.add(eid)

        lower_text = user_text.lower()
        for tok in forbidden_tokens:
            if tok in lower_text:
                raise AssertionError(f"Line {idx} ({eid}): leaked forbidden metadata token '{tok}'.")


def _run_gcloud(args: list[str], capture: bool = True) -> subprocess.CompletedProcess[str]:
    cmd = ["gcloud", *args]
    res = subprocess.run(cmd, text=True, capture_output=capture, check=False)
    if res.returncode != 0:
        raise RuntimeError(
            f"Command failed ({res.returncode}): {' '.join(cmd)}\n"
            f"STDOUT: {res.stdout}\nSTDERR: {res.stderr}"
        )
    return res


def _make_vertex_adc_client(project: str, location: str):
    """Initialize Vertex AI client using Application Default Credentials (not API key)."""
    from google import genai

    # Temporarily mask API key env vars so google-genai strictly uses ADC for Batch API
    saved_env: dict[str, str | None] = {}
    for var in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        saved_env[var] = os.environ.pop(var, None)
    try:
        return genai.Client(vertexai=True, project=project, location=location)
    finally:
        for var, val in saved_env.items():
            if val is not None:
                os.environ[var] = val


def ensure_gcs_bucket(bucket_name: str, project: str, bucket_location: str) -> None:
    uri = f"gs://{bucket_name}"
    check = subprocess.run(
        ["gcloud", "storage", "buckets", "describe", uri, f"--project={project}"],
        text=True,
        capture_output=True,
        check=False,
    )
    if check.returncode == 0:
        return
    print(f"Creating GCS bucket {uri} in location {bucket_location} (project={project})...")
    _run_gcloud(
        [
            "storage",
            "buckets",
            "create",
            uri,
            f"--project={project}",
            f"--location={bucket_location}",
            "--uniform-bucket-level-access",
        ]
    )


def cmd_prepare(args: argparse.Namespace) -> None:
    paths = artifact_paths_for_file(args.file)
    thinking_level = normalize_thinking_level(args.thinking_level)
    judge_cfg = load_judge_prompt(args.judge_prompt)

    records = load_generations(paths["input_path"])
    blinded_rows, key_rows = build_blinded_sample(
        records=records,
        blinded_csv=paths["blinded_csv"],
        key_csv=paths["key_csv"],
        include_all=True,
        seed=args.seed,
        pairs_csv=args.pairs_csv,
    )

    selected_rows = blinded_rows[: args.limit] if args.limit is not None else blinded_rows
    paths["batch_jsonl"].parent.mkdir(parents=True, exist_ok=True)
    with paths["batch_jsonl"].open("w", encoding="utf-8") as f:
        for row in selected_rows:
            req_obj = build_single_pun_request(
                row=row,
                judge_cfg=judge_cfg,
                thinking_level=thinking_level,
                max_output_tokens=args.max_output_tokens,
            )
            f.write(json.dumps(req_obj, ensure_ascii=False) + "\n")

    verify_batch_jsonl_isolation(paths["batch_jsonl"], expected_count=len(selected_rows))

    print(f"Prepared Vertex AI Batch input from: {paths['input_path'].name}")
    print(f"  Blinded CSV:  {paths['blinded_csv']} ({len(blinded_rows)} total valid puns)")
    print(f"  Private key:  {paths['key_csv']} ({len(key_rows)} rows)")
    print(f"  Batch JSONL:  {paths['batch_jsonl']} ({len(selected_rows)} isolated requests)")
    print(
        f"  Judge config: model={args.judge_model}, thinking_level={thinking_level}, "
        f"max_output_tokens={args.max_output_tokens}, prompt_v={judge_cfg.get('version')}"
    )
    print("  Isolation check PASSED: 1 pun per request, unique Eval IDs, 0 metadata leaks.")


def cmd_submit(args: argparse.Namespace) -> None:
    from google.genai import types

    paths = artifact_paths_for_file(args.file)
    if not paths["batch_jsonl"].exists():
        raise FileNotFoundError(
            f"Batch input JSONL not found: {paths['batch_jsonl']}. Run `prepare --file {args.file}` first."
        )

    line_count = sum(1 for l in paths["batch_jsonl"].open("r", encoding="utf-8") if l.strip())
    verify_batch_jsonl_isolation(paths["batch_jsonl"], expected_count=line_count)

    stem = str(paths["stem"])
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    ensure_gcs_bucket(args.bucket, project=args.project, bucket_location=args.bucket_location)

    input_gcs_uri = f"gs://{args.bucket}/inputs/{stem}/{run_id}/requests.jsonl"
    output_gcs_prefix = f"gs://{args.bucket}/outputs/{stem}/{run_id}/"

    print(f"Uploading {paths['batch_jsonl']} ({line_count} requests) -> {input_gcs_uri}")
    _run_gcloud(["storage", "cp", str(paths["batch_jsonl"]), input_gcs_uri])

    judge_cfg = load_judge_prompt(args.judge_prompt)
    thinking_level = normalize_thinking_level(args.thinking_level)
    client = _make_vertex_adc_client(project=args.project, location=args.location)

    display_name = f"spanglish-eval-{stem}-{run_id}"[:128]
    print(
        f"Submitting Vertex AI Batch job (model={args.judge_model}, location={args.location}, "
        f"requests={line_count})..."
    )
    batch_job = client.batches.create(
        model=args.judge_model,
        src=input_gcs_uri,
        config=types.CreateBatchJobConfig(
            dest=output_gcs_prefix,
            display_name=display_name,
        ),
    )

    job_meta = {
        "job_name": batch_job.name,
        "display_name": display_name,
        "state": str(batch_job.state),
        "project": args.project,
        "location": args.location,
        "judge_model": args.judge_model,
        "judge_thinking_level": thinking_level,
        "judge_prompt_version": str(judge_cfg.get("version", "unknown")),
        "source_file": str(paths["input_path"]),
        "blinded_csv": str(paths["blinded_csv"]),
        "key_csv": str(paths["key_csv"]),
        "batch_jsonl": str(paths["batch_jsonl"]),
        "request_count": line_count,
        "input_gcs_uri": input_gcs_uri,
        "output_gcs_prefix": output_gcs_prefix,
        "submitted_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    paths["job_json"].write_text(json.dumps(job_meta, indent=2) + "\n", encoding="utf-8")

    print(f"Batch job submitted successfully!")
    print(f"  Job name:     {batch_job.name}")
    print(f"  State:        {batch_job.state}")
    print(f"  Job metadata: {paths['job_json']}")
    print(
        f"\nYou can close your laptop now. Check progress later with:\n"
        f"  python src/batch_eval_vertex.py status --file {args.file}"
    )


def _load_job_meta(paths: dict[str, Path], file_arg: str) -> dict[str, Any]:
    if not paths["job_json"].exists():
        raise FileNotFoundError(
            f"Job metadata not found: {paths['job_json']}. Run `submit --file {file_arg}` first."
        )
    return json.loads(paths["job_json"].read_text(encoding="utf-8"))


def cmd_status(args: argparse.Namespace) -> None:
    paths = artifact_paths_for_file(args.file)
    meta = _load_job_meta(paths, args.file)
    client = _make_vertex_adc_client(project=meta["project"], location=meta["location"])

    terminal_states = {
        "JOB_STATE_SUCCEEDED",
        "JOB_STATE_FAILED",
        "JOB_STATE_CANCELLED",
        "JOB_STATE_EXPIRED",
    }

    while True:
        job = client.batches.get(name=meta["job_name"])
        state_str = getattr(job.state, "name", str(job.state))
        dest_uri = getattr(getattr(job, "dest", None), "gcs_uri", None) or meta["output_gcs_prefix"]
        err = getattr(job, "error", None)
        print(
            f"[{datetime.now(timezone.utc).strftime('%H:%M:%S UTC')}] "
            f"Job: {job.name} | State: {state_str} | Dest: {dest_uri}"
        )
        if err:
            print(f"  Error: {err}")

        meta["state"] = state_str
        meta["dest_gcs_uri"] = dest_uri
        paths["job_json"].write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

        if not args.wait or state_str in terminal_states:
            break
        time.sleep(args.poll_seconds)


def _extract_response_text(response_obj: dict[str, Any]) -> str:
    candidates = response_obj.get("candidates") or []
    if not candidates:
        return ""
    parts = (candidates[0].get("content") or {}).get("parts") or []
    # Skip internal thought parts (if any) and concatenate text parts
    text_chunks = [
        str(p.get("text", ""))
        for p in parts
        if isinstance(p, dict) and p.get("text") and not p.get("thought")
    ]
    return "".join(text_chunks).strip()


def _parse_prediction_line(raw_obj: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """Return (eval_id, parsed_fields) from a single Vertex Batch output line."""
    req = raw_obj.get("request") or {}
    contents = req.get("contents") or []
    req_text = ""
    if contents and isinstance(contents[0], dict):
        parts = contents[0].get("parts") or []
        if parts and isinstance(parts[0], dict):
            req_text = str(parts[0].get("text", ""))

    match = EVAL_ID_RE.search(req_text)
    eval_id = match.group(1) if match else ""

    status_msg = str(raw_obj.get("status", "")).strip()
    resp = raw_obj.get("response") or {}
    usage = resp.get("usageMetadata") or {}
    thoughts_tok = usage.get("thoughtsTokenCount", "")
    output_tok = usage.get("candidatesTokenCount", "")

    if status_msg:
        return eval_id, {
            "judge_error": f"batch_status: {status_msg}",
            "judge_thoughts_tokens": thoughts_tok,
            "judge_output_tokens": output_tok,
        }

    raw_text = _extract_response_text(resp)
    if not raw_text:
        finish = ""
        cands = resp.get("candidates") or []
        if cands:
            finish = str(cands[0].get("finishReason", ""))
        return eval_id, {
            "judge_error": f"empty_response (finishReason={finish})",
            "judge_thoughts_tokens": thoughts_tok,
            "judge_output_tokens": output_tok,
        }

    # Strip accidental markdown fences if present
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.DOTALL).strip()

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        return eval_id, {
            "judge_error": f"json_decode_error: {exc} | raw={raw_text[:200]}",
            "judge_thoughts_tokens": thoughts_tok,
            "judge_output_tokens": output_tok,
        }

    resp_eid = str(parsed.get("eval_id", "")).strip()
    if not eval_id and resp_eid:
        eval_id = resp_eid

    warnings: list[str] = []
    if eval_id and resp_eid and eval_id != resp_eid:
        warnings.append(f"eval_id_mismatch(req={eval_id}, resp={resp_eid})")

    return eval_id, {
        "pun_success_0_1": parsed.get("pun_success_0_1", ""),
        "funniness_1_5": parsed.get("funniness_1_5", ""),
        "acceptability_1_5": parsed.get("acceptability_1_5", ""),
        "error_category": str(parsed.get("error_category", "")).strip(),
        "error_notes": re.sub(r"\s+", " ", str(parsed.get("error_notes", "")).strip()),
        "judge_thoughts_tokens": thoughts_tok,
        "judge_output_tokens": output_tok,
        "judge_error": "; ".join(warnings),
    }


def print_scored_summary(rows: list[dict[str, Any]]) -> None:
    by_method: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_method[str(r.get("method", "unknown"))].append(r)

    print("\n" + "=" * 86)
    print("LLM-AS-A-JUDGE EVALUATION SUMMARY (gemini-4-hydrogen)")
    print("=" * 86)
    print(
        f"{'Method':<22} {'Total':>5} {'OK':>5} {'Err':>4} "
        f"{'Success %':>10} {'Funniness':>10} {'Accept.':>9}"
    )
    print("-" * 86)

    err_cats: Counter[str] = Counter()
    for method in (*VALID_METHODS, *(m for m in sorted(by_method) if m not in VALID_METHODS)):
        m_rows = by_method.get(method, [])
        if not m_rows:
            continue
        ok_rows = [
            r for r in m_rows
            if not str(r.get("judge_error", "")).strip()
            and str(r.get("pun_success_0_1", "")).strip() != ""
        ]
        n_ok = len(ok_rows)
        n_err = len(m_rows) - n_ok
        if n_ok:
            succ_pct = 100.0 * sum(int(r["pun_success_0_1"]) for r in ok_rows) / n_ok
            mean_fun = sum(float(r["funniness_1_5"]) for r in ok_rows) / n_ok
            mean_acc = sum(float(r["acceptability_1_5"]) for r in ok_rows) / n_ok
            for r in ok_rows:
                err_cats[str(r.get("error_category", "unknown"))] += 1
        else:
            succ_pct = mean_fun = mean_acc = 0.0

        print(
            f"{method:<22} {len(m_rows):>5} {n_ok:>5} {n_err:>4} "
            f"{succ_pct:>9.1f}% {mean_fun:>10.2f} {mean_acc:>9.2f}"
        )

    if err_cats:
        print("\nError category distribution:", dict(err_cats.most_common()))


def cmd_collect(args: argparse.Namespace) -> None:
    paths = artifact_paths_for_file(args.file)
    meta = _load_job_meta(paths, args.file)
    client = _make_vertex_adc_client(project=meta["project"], location=meta["location"])

    job = client.batches.get(name=meta["job_name"])
    state_str = getattr(job.state, "name", str(job.state))
    if state_str != "JOB_STATE_SUCCEEDED" and not args.force:
        raise RuntimeError(
            f"Batch job is not finished yet (state={state_str}). "
            f"Wait for JOB_STATE_SUCCEEDED or pass --force."
        )

    dest_uri = getattr(getattr(job, "dest", None), "gcs_uri", None) or meta["output_gcs_prefix"]
    dest_prefix = dest_uri.rstrip("/") + "/"
    ls_res = _run_gcloud(["storage", "ls", "-r", dest_prefix])
    pred_uris = [
        line.strip()
        for line in ls_res.stdout.splitlines()
        if line.strip().endswith(".jsonl")
    ]
    if not pred_uris:
        raise RuntimeError(f"No .jsonl prediction files found under {dest_prefix}")

    pred_dir = paths["predictions_dir"]
    pred_dir.mkdir(parents=True, exist_ok=True)
    local_pred_files: list[Path] = []
    for idx, uri in enumerate(pred_uris, start=1):
        local_f = pred_dir / f"predictions_{idx:02d}.jsonl"
        _run_gcloud(["storage", "cp", uri, str(local_f)])
        local_pred_files.append(local_f)

    # Parse all downloaded predictions keyed by eval_id
    preds_by_id: dict[str, dict[str, Any]] = {}
    for pf in local_pred_files:
        for line in pf.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            eid, parsed = _parse_prediction_line(json.loads(line))
            if eid:
                preds_by_id[eid] = parsed

    # Load private key & blinded sheet for complete join
    with Path(meta["key_csv"]).open("r", encoding="utf-8", newline="") as f:
        key_by_id = {r["eval_id"]: r for r in csv.DictReader(f)}
    with Path(meta["blinded_csv"]).open("r", encoding="utf-8", newline="") as f:
        blinded_by_id = {r["eval_id"]: r for r in csv.DictReader(f)}

    # Collect rows corresponding to the submitted requests (supports pilot --limit runs cleanly)
    submitted_ids: list[str] = []
    with Path(meta["batch_jsonl"]).open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            txt = obj["request"]["contents"][0]["parts"][0]["text"]
            m = EVAL_ID_RE.search(txt)
            if m:
                submitted_ids.append(m.group(1))

    scored_rows: list[dict[str, Any]] = []
    for eid in submitted_ids:
        k = key_by_id.get(eid, {})
        b = blinded_by_id.get(eid, {})
        p = preds_by_id.get(eid, {"judge_error": "missing_from_batch_output"})
        scored_rows.append(
            {
                "eval_id": eid,
                "pair_id": int(k["pair_id"]) if k.get("pair_id") else "",
                "method": k.get("method", ""),
                "model": k.get("model", ""),
                "temperature": k.get("temperature", ""),
                "thinking_level": k.get("thinking_level", ""),
                "prompt_version": k.get("prompt_version", ""),
                "contains_pw": k.get("contains_pw", ""),
                "spanish_word": b.get("spanish_word", k.get("spanish_word", "")),
                "spanish_ipa": b.get("spanish_ipa", ""),
                "spanish_meaning": b.get("spanish_meaning", ""),
                "english_word": b.get("english_word", k.get("english_word", "")),
                "english_ipa": b.get("english_ipa", ""),
                "english_meaning": b.get("english_meaning", ""),
                "context_word": k.get("context_word", ""),
                "generated_pun": b.get("generated_pun", ""),
                "pun_success_0_1": p.get("pun_success_0_1", ""),
                "funniness_1_5": p.get("funniness_1_5", ""),
                "acceptability_1_5": p.get("acceptability_1_5", ""),
                "error_category": p.get("error_category", ""),
                "error_notes": p.get("error_notes", ""),
                "judge_model": meta["judge_model"],
                "judge_thinking_level": meta["judge_thinking_level"],
                "judge_prompt_version": meta["judge_prompt_version"],
                "judge_thoughts_tokens": p.get("judge_thoughts_tokens", ""),
                "judge_output_tokens": p.get("judge_output_tokens", ""),
                "judge_error": p.get("judge_error", ""),
            }
        )

    method_rank = {m: i for i, m in enumerate(VALID_METHODS)}
    scored_rows.sort(
        key=lambda r: (
            int(r["pair_id"]) if str(r["pair_id"]).isdigit() else 999999,
            method_rank.get(str(r["method"]), 999),
        )
    )

    out_csv = args.output or paths["scored_csv"]
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SCORED_COLUMNS)
        writer.writeheader()
        writer.writerows(scored_rows)

    print(f"Downloaded {len(pred_uris)} prediction shard(s) -> {pred_dir}")
    print(f"Joined {len(scored_rows)} evaluated items -> {out_csv}")
    print_scored_summary(scored_rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Vertex AI Batch LLM-as-a-Judge pipeline (1 isolated request per pun)."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # prepare
    p_prep = sub.add_parser("prepare", help="Blind a generation CSV and build Vertex Batch JSONL.")
    p_prep.add_argument("--file", required=True, help="CSV filename in results/generations/ or full path.")
    p_prep.add_argument("--pairs-csv", type=Path, default=DEFAULT_PAIRS_CSV)
    p_prep.add_argument("--judge-prompt", type=Path, default=DEFAULT_JUDGE_PROMPT)
    p_prep.add_argument("--judge-model", default=DEFAULT_JUDGE_MODEL)
    p_prep.add_argument("--thinking-level", default=DEFAULT_THINKING_LEVEL)
    p_prep.add_argument("--max-output-tokens", type=int, default=DEFAULT_MAX_OUTPUT_TOKENS)
    p_prep.add_argument("--seed", type=int, default=42)
    p_prep.add_argument("--limit", type=int, default=None, help="Optional limit (e.g., 4 for pilot).")
    p_prep.set_defaults(func=cmd_prepare)

    # submit
    p_sub = sub.add_parser("submit", help="Upload prepared JSONL to GCS and submit Vertex Batch job.")
    p_sub.add_argument("--file", required=True, help="CSV filename in results/generations/ or full path.")
    p_sub.add_argument("--project", default=DEFAULT_PROJECT)
    p_sub.add_argument("--location", default=DEFAULT_LOCATION)
    p_sub.add_argument("--bucket", default=DEFAULT_BUCKET)
    p_sub.add_argument("--bucket-location", default=DEFAULT_BUCKET_LOCATION)
    p_sub.add_argument("--judge-model", default=DEFAULT_JUDGE_MODEL)
    p_sub.add_argument("--judge-prompt", type=Path, default=DEFAULT_JUDGE_PROMPT)
    p_sub.add_argument("--thinking-level", default=DEFAULT_THINKING_LEVEL)
    p_sub.set_defaults(func=cmd_submit)

    # status
    p_stat = sub.add_parser("status", help="Check status of the submitted Vertex Batch job.")
    p_stat.add_argument("--file", required=True, help="CSV filename in results/generations/ or full path.")
    p_stat.add_argument("--wait", action="store_true", help="Poll until job reaches a terminal state.")
    p_stat.add_argument("--poll-seconds", type=int, default=30)
    p_stat.set_defaults(func=cmd_status)

    # collect
    p_col = sub.add_parser("collect", help="Download predictions, join private key, export scored CSV.")
    p_col.add_argument("--file", required=True, help="CSV filename in results/generations/ or full path.")
    p_col.add_argument("--output", type=Path, default=None, help="Optional custom output CSV path.")
    p_col.add_argument("--force", action="store_true", help="Collect even if state != SUCCEEDED.")
    p_col.set_defaults(func=cmd_collect)

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
