# Final Write-Up / Report Notes

> **Report Constraints & Logistics**
> - Length: up to 10 pages (no strict outline/format required).
> - Include a **Who Did What** contribution breakdown as an appendix.
> - Link the GitHub repository in the appendices.

---

## Report Outline

### 1. Introduction
- What is the problem, why is it important, and what are we going to do?

### 2. Background
- How have others tried to solve similar problems? What systems, datasets, and algorithms have been developed, and how successful were they?
- *Note:* Back up this section with strong references (Section 6) — good references directly strengthen Section 2.

### 3. Our Approach
- What data are we using (`data/spanglish_pun_pairs_130_clean.csv`, 130 pairs) and why?
- What tools, models, and prompting strategies (`baseline`, `contextually_aligned`, `question_answer`, `subject_masked`) are we using, and why is this approach a good fit?

### 4. Our Analysis
- How do we evaluate the outcomes (automated LLM-as-a-Judge via `gemini-4-hydrogen` + human evaluation on Pun Success `0/1`, Funniness `1–5`, Acceptability `1–5`)?
- What results did we get, and why are they significant?

### 5. Conclusions & Limitations
- What did we learn, what should happen next, and what were the limitations?

#### Limitations & Future Work Ideas
1. **Single-word pairs vs. multi-word phrases:** Current few-shot pairs focus mostly on single words — expanding to multi-word phonetic phrases is strong future work.
2. **Spoken performance & pronunciation:** Delivery makes all the difference in whether a cross-lingual phonetic pun lands; reading it silently is not even close to hearing it spoken aloud.
3. **Bilingual audience requirement:** Understanding Spanglish puns requires solid proficiency in both Spanish and English.
4. **Directionality (English-dominant vs. Spanish-dominant):** Most generated puns use an English matrix sentence with a few Spanish words, requiring stronger English proficiency to understand. Future experiment: test bidirectional puns and evaluate with native Spanish speakers learning English as a second language (ESL).

### 6. References
- Should back up Section 2 (Background) — e.g., Asapu et al. (2025), Sarrof (2025), Attardo & Raskin (1991), Attardo (2020), Miller et al. (2017), Castro et al. (2018), He et al. (2019), Mortensen et al. (2018).

### 7. Appendices
- Link to the repository.
- **Who Did What** contribution breakdown.

---

## Experiment Log & Engineering Findings So Far *(Shared Notes for Write-Up)*

### 1. Model Selection & Configuration Lessons
- **Initial baseline (`gemini-3.5-flash-lite`):** Non-thinking default (`thoughts_token_count=None`), ran cleanly at `max_output_tokens=200`, `temperature=0.7`. The first free-tier run hit 429 rate limits (156 errors across 520 tasks); retrying with checkpointing resolved those errors.
- **Primary generation model (`gemini-3.8-flash`):** Produces noticeably stronger puns than `3.5-flash-lite`. Complete dataset (`520 / 520`, 0 errors) is saved in `results/generations/generations_gemini_3_8_flash.csv` (`temperature=0.7`, `thinking_level=MEDIUM`).
- **Thinking-model token budget pitfall:** On reasoning models (`gemini-3.8-flash`, `gemini-4-hydrogen`), internal thinking tokens count toward `max_output_tokens`. Setting `max_output_tokens=200` caused `gemini-4-hydrogen` to exhaust the entire budget on reasoning (`FinishReason.MAX_TOKENS`) and return empty strings (`""`). Raising `max_output_tokens` (`4096+`) and adding explicit `--thinking-level` support (`MEDIUM`) fixed this.
- **Sampling parameters on Gemini 4:** Per Vertex AI docs, `gemini-4-hydrogen` ignores custom `temperature`/`top_p` and controls reasoning depth via `thinking_level` (`LOW`, `MEDIUM`, `HIGH`, `XHIGH`).

### 2. Data & Evaluation Edge Cases (Great for Error Analysis)
- **`contains_pw` is surface compliance, not pun validity:** Checking whether the Spanish word (`Pw`) literally appears in the sentence produces `~99–100%` hit rates, even when the output is a literal non-pun or fails phonetically.
- **WordNet first-synset sense ambiguity:** In Phase 1, `wn.synsets(word)[0]` automatically selects the first WordNet synset to build `english_meaning` and `context_word` (`Cw`). For polysemous words this can pick rare or offensive senses — e.g., `pair_id = 83` (`pus` ↔ `poof`) pulled the derogatory British slur sense (`context_word = "gay man, shirtlifter, offensive"`) instead of the magic-disappear interjection `"poof!"`. This caused a safety refusal in `question_answer` and an awkward literal sentence in `subject_masked`, whereas `baseline` (which does not receive `Cw`) still produced a natural magic-trick pun.

### 3. Early Automated Judge Snapshot (`gemini-4-hydrogen`, `MEDIUM`)
Partial results from the first **200 / 520** evaluated `gemini-3.8-flash` puns (in `results/eval/generations_gemini_3_8_flash_hydrogen_scored.csv`; remaining 320 pending):

| Method | Evaluated (`n`) | Pun Success % | Mean Funniness (`1–5`) | Mean Acceptability (`1–5`) |
| :--- | :---: | :---: | :---: | :---: |
| `baseline` | 48 | **68.8%** | **2.77** | **3.46** |
| `subject_masked` | 51 | **54.9%** | 2.49 | 3.12 |
| `question_answer` | 48 | **47.9%** | 2.19 | 3.27 |
| `contextually_aligned` | 53 | **32.1%** | 2.00 | 3.08 |

- **Early error categories (`n = 200`):** `none: 100`, `no_pun: 48`, `weak_phonetic_link: 35`, `wrong_language_usage: 13`, `unnatural_spanglish: 3`, `safety_refusal: 1`.
- **Early takeaway:** Heavy anchoring on noisy WordNet `context_word` triples appears to hurt `contextually_aligned` (32.1% success) compared to `baseline` (68.8%) and `subject_masked` (54.9%). *(Re-verify once all 520 rows are scored and cross-checked with human raters.)*

### 4. Historical Reference — First `gemini-3.5-flash-lite` Free-Tier Run Output
```text
==============================================================================
BATCH QUALITY SUMMARY (first 3.5-flash-lite run before 429 retry)
==============================================================================
Method                 Total    OK  Err  Has Pw %  Avg Wds  Anomalies
------------------------------------------------------------------------------
baseline                 130    95   35     98.9%     20.2          0
contextually_aligned     130    99   31     99.0%     27.1          0
question_answer          130    87   43     98.9%     20.5          0
subject_masked           130    83   47    100.0%     17.7          1
```
