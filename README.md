# make-it-punny-spanglish

**Spanglish, But Make It Punny:** Cross-lingual phonetic homophone mining and structured LLM prompting for Spanish–English code-mixed pun generation.  
Final project for **CMPT 419 / CMPT 983** at Simon Fraser University.

- **Final Report (Overleaf):** https://www.overleaf.com/project/6b19c8f56a26910088772f2e *(active report draft; `project_write_up.md` is an earlier local outline)*

---

## Repository Structure

```text
make-it-punny-spanglish/
├── data/                        # Phase 1 curated dataset (130 Spanish–English pun pairs)
│   └── spanglish_pun_pairs_130_clean.csv
├── notebooks/                   # Interactive notebooks for Phase 1 mining & Phase 2 generation
│   ├── 01_Phase1_Data_Extraction_and_Mining.ipynb
│   └── 02_Phase2_LLM_Pun_Generation.ipynb
├── prompts/                     # Versioned JSON prompt templates (zero few-shot leakage)
│   ├── templates.json           # Phase 2 generation prompts (4 strategies, GTVH-framed)
│   └── judge_prompt.json        # Phase 3 blinded LLM-as-a-Judge evaluation rubric
├── results/
│   ├── generations/             # Phase 2 generated puns (520 outputs: 130 pairs × 4 methods)
│   │   ├── generations_gemini_3_8_flash.csv
│   │   └── generations_gemini_3_8_flash.jsonl
│   └── eval/                    # Phase 3 automated judge scores (520/520) + run logs
│       ├── generations_gemini_3_8_flash_hydrogen_scored.csv
│       └── generations_gemini_3_8_flash_hydrogen_scored.jsonl
├── src/                         # Production Python pipeline scripts
│   ├── spanglish_pun_generator.py  # Gemini API client wrapper for the 4 prompting methods
│   ├── phase_2.py                  # Dataset/template loader, leakage checker, single-run CLI
│   ├── generate_puns.py            # Phase 2 resumable batch generator & CSV exporter
│   ├── build_eval_sample.py        # Method-blinded evaluation sheet & private answer key builder
│   └── batch_eval_vertex.py        # Phase 3 Vertex AI Batch LLM-as-a-Judge pipeline
├── .env.example                 # Template for API key configuration
├── requirements.txt             # Python dependencies
├── project_proposal.md          # Initial project proposal
├── project_write_up.md          # Earlier local draft (superseded by Overleaf report)
└── LICENSE.md                   # CC BY-NC 4.0 License
```

---

## Final Datasets & Outputs

> **CSV vs. JSONL:** Open the **`.csv`** files for analysis or spreadsheets—they are clean, deduplicated tables. The paired **`.jsonl`** files are append-only resumable execution logs (including retry/error records) kept for reproducibility.

| File | Status | Description |
| :--- | :--- | :--- |
| [data/spanglish_pun_pairs_130_clean.csv](data/spanglish_pun_pairs_130_clean.csv) | **Complete (`130` pairs)** | Phase 1 curated Spanish–English `(Pw, Aw, Cw)` tuples (39 audited seeds + 91 mined pairs) with IPA pronunciations, PanPhon similarity, and WordNet context words. |
| [results/generations/generations_gemini_3_8_flash.csv](results/generations/generations_gemini_3_8_flash.csv) | **Complete (`520 / 520` OK)** | Phase 2 outputs across all 130 pairs × 4 prompting strategies (`baseline`, `contextually_aligned`, `question_answer`, `subject_masked`) using `gemini-3.8-flash` (`temperature=0.7`, `thinking_level=MEDIUM`). |
| [results/eval/generations_gemini_3_8_flash_hydrogen_scored.csv](results/eval/generations_gemini_3_8_flash_hydrogen_scored.csv) | **Complete (`520 / 520` scored)** | Phase 3 blinded LLM-as-a-Judge evaluation from `gemini-4-hydrogen` (`thinking_level=MEDIUM`), including `pun_success_0_1`, `funniness_1_5`, `acceptability_1_5`, `error_category`, `error_notes`, and token usage. |

---

## Running End-to-End

### 0. Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Add your Gemini API key to `.env`:

```env
GEMINI_API_KEY=your_gemini_api_key_here
```

For Phase 3 (Vertex AI Batch Prediction), also authenticate with Google Cloud CLI (`gcloud auth login` and `gcloud auth application-default login`) and configure your GCP project/GCS bucket.

---

### Phase 1: Dataset Extraction & Phonetic Homophone Mining

> `data/spanglish_pun_pairs_130_clean.csv` is already committed in this repository, so you can skip directly to Phase 2 unless you want to rebuild the lexicon from raw sources.

1. Download `01_raw_data` and `02_ipa_dicts` from [Google Drive](https://drive.google.com/drive/folders/1WJ6XPOg3ObQNmCHqhYtPUzOx24AUPews?usp=sharing) (excluded from Git via `.gitignore` due to size) and place them inside `data/`:
   ```text
   data/
   ├── 01_raw_data/      # Raw en_eswiki dump files
   └── 02_ipa_dicts/     # English and Spanish IPA pronunciation dictionaries
   ```
2. Run [notebooks/01_Phase1_Data_Extraction_and_Mining.ipynb](notebooks/01_Phase1_Data_Extraction_and_Mining.ipynb) to perform IPA lookup, PanPhon articulatory similarity scoring, four-stage cognate filtering, and WordNet context extraction, producing `data/spanglish_pun_pairs_130_clean.csv`.

---

### Phase 2: Structured LLM Pun Generation

Generate all 520 Spanglish puns (130 pairs × 4 prompting strategies) with automatic JSONL checkpointing/resume and flat CSV export:

```bash
# Optional: verify dataset, prompt templates, and zero few-shot leakage without calling the API
python src/generate_puns.py --dry-run

# Run full 520-pun benchmark (writes both .jsonl and .csv)
python src/generate_puns.py \
  --input data/spanglish_pun_pairs_130_clean.csv \
  --prompts prompts/templates.json \
  --output results/generations/generations_gemini_3_8_flash.jsonl \
  --model gemini-3.8-flash \
  --temperature 0.7 \
  --thinking-level MEDIUM
```

*(You can also run a quick subset with `--limit 10`, or inspect/run interactively via [notebooks/02_Phase2_LLM_Pun_Generation.ipynb](notebooks/02_Phase2_LLM_Pun_Generation.ipynb).)*

---

### Phase 3: Blinded Evaluation (LLM-as-a-Judge & Human Sample)

#### Automated LLM-as-a-Judge (Vertex AI Batch)
Each pun is evaluated in complete isolation (blinded to `method`, `model`, `context_word`, and sibling puns) using `prompts/judge_prompt.json` and `gemini-4-hydrogen` (`MEDIUM`):

```bash
# 1. Blind/shuffle generations and build Vertex AI Batch JSONL
python src/batch_eval_vertex.py prepare --file generations_gemini_3_8_flash.csv

# 2. Upload JSONL to GCS and submit Vertex AI Batch job
python src/batch_eval_vertex.py submit --file generations_gemini_3_8_flash.csv \
  --project <YOUR_GCP_PROJECT> --bucket <YOUR_GCS_BUCKET>

# 3. Monitor job until completion
python src/batch_eval_vertex.py status --file generations_gemini_3_8_flash.csv --wait

# 4. Download predictions, rejoin private key, and export scored CSV
python src/batch_eval_vertex.py collect --file generations_gemini_3_8_flash.csv
```

#### Optional: Standalone Blinded Sheet for Human Evaluation
To create a shuffled, method-blinded sheet (and private answer key) for human annotators:

```bash
python src/build_eval_sample.py \
  --input generations_gemini_3_8_flash.csv \
  --num-pairs 25 \
  --seed 42
```

---

## License

This work is licensed under a [Creative Commons Attribution-NonCommercial 4.0 International License](https://creativecommons.org/licenses/by-nc/4.0/). See [LICENSE.md](./LICENSE.md) for the full text.
