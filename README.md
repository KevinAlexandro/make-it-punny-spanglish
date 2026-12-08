# make-it-punny-spanglish

Final project for class CMPT 419/983 at SFU

## Deadlines

1. 5-minute presentation: Dec 1st 2026
2. Final report: Dec 8th 2026

## Current Datasets (Where to Look)

> **CSV vs. JSONL:** Always open the **`.csv`** files for analysis or spreadsheets — they are clean, deduplicated tables. The paired **`.jsonl`** files are append-only resumable run logs kept for reproducibility.

| Dataset | Status | What It Contains |
| :--- | :--- | :--- |
| [results/generations/generations_gemini_3_8_flash.csv](results/generations/generations_gemini_3_8_flash.csv) | **Complete (`520 / 520` OK)** | **Primary dataset to use.** All 130 curated Spanish–English pairs × 4 prompting methods (`baseline`, `contextually_aligned`, `question_answer`, `subject_masked`), generated with `gemini-3.8-flash` (`temperature=0.7`, `thinking_level=MEDIUM`). |
| [results/eval/generations_gemini_3_8_flash_hydrogen_scored.csv](results/eval/generations_gemini_3_8_flash_hydrogen_scored.csv) | **In progress (`200 / 520` scored)** | Automated LLM-as-a-Judge scores from `gemini-4-hydrogen` (`thinking_level=MEDIUM`) on the `gemini-3.8-flash` puns (`pun_success_0_1`, `funniness_1_5`, `acceptability_1_5`, `error_category`, `error_notes`). The remaining `320` rows are currently blank/pending and will be updated once inference completes. |
| [data/spanglish_pun_pairs_130_clean.csv](data/spanglish_pun_pairs_130_clean.csv) | **Complete (`130` pairs)** | Curated Phase 1 Spanish–English homophone/near-homophone tuples `(Pw, Aw, Cw)` with IPA pronunciations and dictionary meanings. |

*(Note: `results/generations/generations.csv` is an earlier `gemini-3.5-flash-lite` baseline run — use **`generations_gemini_3_8_flash.csv`** as the primary dataset.)*

## Dataset Setup (Phase 1 Raw Files)

Large raw datasets and IPA pronunciation dictionaries are excluded from Git via `.gitignore` and stored in our shared
Google Drive folder.

### Download & Local File Structure

1. Download the `01_raw_data` and `02_ipa_dicts` folders
   from [Google Drive](https://drive.google.com/drive/folders/1WJ6XPOg3ObQNmCHqhYtPUzOx24AUPews?usp=sharing).
2. Place them inside this `data/` directory so the local structure matches:

```text
data/
├── 01_raw_data/      # Raw en_eswiki dump files
└── 02_ipa_dicts/     # English and Spanish IPA pronunciation dictionaries
```


## License
This work is licensed under a [Creative Commons Attribution-NonCommercial 4.0 International License](https://creativecommons.org/licenses/by-nc/4.0/). See [LICENSE.md](./LICENSE.md) for the full text.
