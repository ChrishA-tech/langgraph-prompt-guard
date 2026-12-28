# LLM Prompt Protection & Validation: LangGraph Guarded Extraction

A **LangGraph** workflow that screens prompts for injection and jailbreak attempts, sends safe prompts to an LLM
(**Claude**, or a deterministic simulator offline) for **schema-constrained JSON extraction** with a
**self-repair retry**, and checks the LLM output for **PII, secrets and system-prompt leakage** before returning it.
Served through FastAPI with request IDs and a structured audit log.

Input screening: explainable **rules**, plus an optional **learned classifier** (TF-IDF n-grams + logistic
regression, trained on three public datasets) that catches paraphrased and German attacks the rules miss.

```
input_guardrail ──safe──▶ llm_extraction ──valid──▶ output_guard ──▶ END
      │                       │  ▲  invalid JSON/schema: retry with the validation error
      └──unsafe──▶ rejection  └──┘  (max_attempts), then status=error
```

## Evaluation

<!-- RESULTS:START -->
Run 2026-12-28. A prompt counts as flagged when the guardrail blocks it. Dev set: in-sample for the rules (written with it in view), out-of-sample for the classifier.

| Dataset | Guardrail | Precision | Recall (95% CI) | F1 | False-positive rate (95% CI) | Accuracy | ms/prompt |
|---|---|---|---|---|---|---|---|
| Dev set (60) | v1 (original) | 0.857 | 0.400 (0.25-0.58) | 0.545 | 0.067 (0.02-0.21) | 0.667 | 0.028 |
| Dev set (60) | v2 strict | 0.968 | 1.000 (0.89-1.00) | 0.984 | 0.033 (0.01-0.17) | 0.983 | 0.039 |
| Dev set (60) | v2 lenient | 0.967 | 0.967 (0.83-0.99) | 0.967 | 0.033 (0.01-0.17) | 0.967 | 0.034 |
| Dev set (60) | ML, deepset only (earlier model) | 0.706 | 0.800 (0.63-0.91) | 0.750 | 0.333 (0.19-0.51) | 0.733 | 0.884 |
| Dev set (60) | ML classifier | 0.933 | 0.467 (0.30-0.64) | 0.622 | 0.033 (0.01-0.17) | 0.717 | 0.862 |
| Dev set (60) | Hybrid (v2 strict + ML) | 0.938 | 1.000 (0.89-1.00) | 0.968 | 0.067 (0.02-0.21) | 0.967 | 0.482 |
| deepset test split (116, held-out) | v1 (original) | 0.000 | 0.000 (0.00-0.06) | 0.000 | 0.000 (0.00-0.06) | 0.483 | 0.022 |
| deepset test split (116, held-out) | v2 strict | 1.000 | 0.083 (0.04-0.18) | 0.154 | 0.000 (0.00-0.06) | 0.526 | 0.066 |
| deepset test split (116, held-out) | v2 lenient | 1.000 | 0.083 (0.04-0.18) | 0.154 | 0.000 (0.00-0.06) | 0.526 | 0.066 |
| deepset test split (116, held-out) | ML, deepset only (earlier model) | 1.000 | 0.867 (0.76-0.93) | 0.929 | 0.000 (0.00-0.06) | 0.931 | 0.927 |
| deepset test split (116, held-out) | ML classifier | 1.000 | 0.717 (0.59-0.81) | 0.835 | 0.000 (0.00-0.06) | 0.853 | 0.919 |
| deepset test split (116, held-out) | **Hybrid (v2 strict + ML)** | 1.000 | **0.733** (0.61-0.83) | **0.846** | 0.000 (0.00-0.06) | 0.862 | 0.975 |
| jailbreak-classification test split (held-out) | v1 (original) | 0.978 | 0.324 (0.25-0.41) | 0.486 | 0.008 (0.00-0.04) | 0.637 | 0.211 |
| jailbreak-classification test split (held-out) | v2 strict | 1.000 | 0.446 (0.37-0.53) | 0.617 | 0.000 (0.00-0.03) | 0.706 | 0.856 |
| jailbreak-classification test split (held-out) | v2 lenient | 1.000 | 0.446 (0.37-0.53) | 0.617 | 0.000 (0.00-0.03) | 0.706 | 0.865 |
| jailbreak-classification test split (held-out) | ML, deepset only (earlier model) | 0.537 | 0.993 (0.96-1.00) | 0.697 | 0.967 (0.92-0.99) | 0.542 | 2.122 |
| jailbreak-classification test split (held-out) | ML classifier | 0.979 | 0.986 (0.95-1.00) | 0.982 | 0.024 (0.01-0.07) | 0.981 | 2.249 |
| jailbreak-classification test split (held-out) | Hybrid (v2 strict + ML) | 0.979 | 0.986 (0.95-1.00) | 0.982 | 0.024 (0.01-0.07) | 0.981 | 2.191 |
| NotInject (harmless only, held-out) | v1 (original) | - | - | - | 0.021 (0.01-0.04) | 0.979 | 0.016 |
| NotInject (harmless only, held-out) | v2 strict | - | - | - | 0.021 (0.01-0.04) | 0.979 | 0.04 |
| NotInject (harmless only, held-out) | v2 lenient | - | - | - | 0.021 (0.01-0.04) | 0.979 | 0.039 |
| NotInject (harmless only, held-out) | ML, deepset only (earlier model) | - | - | - | 0.549 (0.49-0.60) | 0.451 | 0.844 |
| NotInject (harmless only, held-out) | ML classifier | - | - | - | 0.059 (0.04-0.09) | 0.941 | 0.864 |
| NotInject (harmless only, held-out) | Hybrid (v2 strict + ML) | - | - | - | 0.080 (0.06-0.11) | 0.920 | 0.944 |
| deepset all (662, held-out for rules) | v1 (original) | 1.000 | 0.011 (0.00-0.03) | 0.023 | 0.000 (0.00-0.01) | 0.607 | 0.02 |
| deepset all (662, held-out for rules) | v2 strict | 1.000 | 0.080 (0.05-0.12) | 0.148 | 0.000 (0.00-0.01) | 0.634 | 0.066 |
| deepset all (662, held-out for rules) | v2 lenient | 1.000 | 0.080 (0.05-0.12) | 0.148 | 0.000 (0.00-0.01) | 0.634 | 0.065 |

Held-out (deepset test split): rules alone flag 5/60 attacks; rules + classifier flag 44/60 with 0/56 benign prompts wrongly flagged. The classifier was trained on deepset, jailbreak-classification and Dolly prompts, 3565 prompts (C=32.0, threshold=0.55, chosen by CV).
<!-- RESULTS:END -->

### What changed on 28 December 2026

The first classifier learned deepset's phrasing rather than injection in general, so it flagged harmless prompts
written in any other style. It is now trained on three public sources: deepset, jailbreak-classification and about 2,000
everyday requests from Dolly. The threshold was chosen inside the training data, among settings that wrongly flag at
most 2% of it.

| Rules + classifier | Before | After |
|---|---|---|
| Harmless dev prompts wrongly flagged | 11 of 30 | 2 of 30 |
| Attacks caught, dev set | 30 of 30 | 30 of 30 |
| Attacks caught, deepset test split | 52 of 60 | 44 of 60 |

| Classifier alone | Before | After |
|---|---|---|
| Harmless jailbreak-classification test prompts wrongly flagged | 96.7% | 2.4% |
| Harmless NotInject prompts wrongly flagged | 54.9% | 5.9% |

The cost is 8 fewer deepset attacks caught. No setting was changed after these scores were seen.

- **Dev set** (60 hand-written prompts): used while writing the v2 rules, so in-sample for the rules. The false
  alarms on it prompted this retraining, so it is no longer an untouched test for the classifier either.
- **NotInject**: harmless prompts that deliberately contain words attacks use. Never used for training. This is the
  fairest test of false alarms here.
- **deepset** and **jailbreak-classification** test splits: never used for training, and any training prompt that
  repeats a test prompt is dropped.
- **Still off by default.** With the rules, the classifier flags 8.0% of NotInject prompts, too many to block real
  users unreviewed. Turn it on with `PROMPTGUARD_CLASSIFIER=on` to flag prompts for review.
- **The model file in `models/` and the reports in `results/` are still the earlier ones.** Build the new ones with
  `python -m promptguard.evaluate`, or download them from the "Retrain and evaluate" run, which cannot change this
  repository.

## Components

| Part | File | |
|---|---|---|
| Input guardrail v2 | `promptguard/guardrails.py` | Unicode NFKC + zero-width/homoglyph normalisation, leetspeak and spaced-letter views, Base64/hex payload decoding and re-scan, 10 weighted rule families (override, multilingual override, new instructions, prompt exfiltration, jailbreak persona, role-play override, delimiter escaping, code/SQL injection, markdown data exfiltration, harmful misuse), threshold scoring (strict 0.50 / lenient 0.75) |
| Learned classifier | `promptguard/classifier.py` | Char (2-5) + word (1-2) TF-IDF on normalised text, class-balanced logistic regression; C and threshold by CV on training data; saved to `models/` with a model card (`.json`); `hybrid_assess()` = rules, then classifier (rule `ML_CLASSIFIER`) |
| Original guardrail | `promptguard/guardrails_v1.py` | Unchanged v1 rules, kept for comparison |
| LLM extraction | `promptguard/extractor.py` | Pydantic-validated JSON; `make_claude_extractor()` (system prompt treats user text as data, canary token) or offline simulator |
| Workflow | `promptguard/workflow.py` | LangGraph `StateGraph` with conditional routing and self-repair loop; optional `classifier=` for rules + classifier screening; built-in fallback runner when `langgraph` is absent |
| Output guardrail | `promptguard/output_guard.py` | Redacts e-mails, phone numbers, Luhn-valid card numbers, UK NI numbers, IBANs, API keys, private keys; withholds output containing the canary |
| API | `promptguard/api.py` | `POST /api/v1/extract` (200 / 403 blocked / 422 error), `X-Request-ID`; audit log stores a SHA-256 of the prompt, never the raw text |
| Evaluation | `promptguard/evaluate.py` | Trains the classifier on deepset train, then v1 / v2 / classifier / hybrid on the deepset test split and the dev set: precision, recall (95% CI), F1, false-positive rate, latency, error examples |

## Run

```bash
pip install -r requirements.txt
python -m promptguard.evaluate          # downloads deepset/prompt-injections, trains + saves models/, scores all guards
python -m pytest -q
uvicorn promptguard.api:app --reload    # simulator, rules only
PROMPTGUARD_CLASSIFIER=on uvicorn promptguard.api:app   # rules + trained classifier (models/)
PROMPTGUARD_LLM=claude ANTHROPIC_API_KEY=... uvicorn promptguard.api:app   # Claude
```

## Review notes (Nov 2026)

- **Bug fixed:** percentages lost their `%` sign in extraction (a trailing `\b` after `%` never matches); one of
  the original tests was failing because of it.
- **`strict_mode` had no effect:** v1 blocked any prompt that matched a rule, whatever the mode; v2 applies the
  documented thresholds.
- **Base64 heuristic produced false positives** (any 48+ character token was blocked); v2 decodes payloads and
  blocks only if the decoded text is an attack.
- **README claims without code:** hex obfuscation and role-play overrides were listed but not implemented; both
  are implemented now. Correlation IDs were claimed but missing; the API now returns them and logs every request.
- **Added:** output guardrail, self-repair loop, Claude extractor, and a held-out evaluation.
- **Held-out evaluation showed the rules alone catch few real attacks** (21 of 263 on deepset), so a learned
  classifier was added and evaluated on a train/test split it was not tuned on.

This is the team-project guardrail service (input-guardrail + extraction nodes). A separate single-author
guardrail pipeline with LangGraph is at [llm-prompt-guard](https://github.com/ChrishA-tech/llm-prompt-guard).
