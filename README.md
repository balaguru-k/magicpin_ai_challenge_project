# Vera Bot — magicpin AI Challenge Submission

## Approach

### Architecture
A FastAPI HTTP server with a 4-context LLM composition engine:

```
Judge → POST /v1/context  →  ContextStore (versioned, in-memory)
Judge → POST /v1/tick     →  TriggerRouter → Composer → LLM → Validator → actions[]
Judge → POST /v1/reply    →  AutoReplyDetector + IntentClassifier → ConversationHandler → LLM
```

### Composition Strategy

**Trigger-Kind Routing** — 20+ specialized prompt framings, one per trigger kind. A `research_digest` trigger gets source-citation framing; a `recall_due` gets slot-offering framing; a `competitor_opened` gets curiosity+loss-aversion framing. This avoids one-size-fits-all prompts.

**Specificity Extraction** — Before calling the LLM, we extract ≥2 concrete facts from the 4 contexts (CTR vs peer median, lapsed patient count, trial_n, source citation, slot times, metric deltas). These are injected as "anchor facts" the LLM must use.

**Voice Matching** — Category voice profile (tone, taboos, register) is injected into the system prompt. Dentist messages get `peer_clinical` tone; salon messages get warm-practical tone. Hindi-English code-mix is applied when `languages` includes `hi`.

**Compulsion Levers** — Each prompt explicitly asks for ≥2 of: specificity, loss aversion, social proof, effort externalization, curiosity, reciprocity, single binary CTA.

### Multi-Turn Handling

**Auto-Reply Detection** — Pattern matching (20+ WhatsApp Business canned phrases) + exact repetition tracking per conversation:
- Turn 1 auto-reply → one gentle nudge to flag for the owner
- Turn 2 same message → `action: wait` (4 hours)
- Turn 3+ → `action: end`

**Intent Transition** — Commit words (yes/ok/let's do it/haan/chalte hain) trigger immediate switch to action mode. Never ask another qualifying question after the merchant says yes.

**Hostile/Decline** — Single-turn graceful exit with suppression.

### Post-LLM Validation
- URL stripping (Meta rejects URLs in WhatsApp templates)
- CTA normalization to valid enum values
- Taboo word detection (from category voice profile)
- Anti-repetition check against conversation history
- Suppression key enforcement

### LLM Provider
Auto-detects from environment: `GOOGLE_API_KEY` → Gemini 2.0 Flash → `ANTHROPIC_API_KEY` → Claude 3.5 Haiku → `OPENAI_API_KEY` → GPT-4o-mini → `DEEPSEEK_API_KEY` → DeepSeek Chat. Template fallback if no key found.

Temperature = 0 for determinism.

## Setup & Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Configure LLM key
cp .env.example .env
# Edit .env — add your GOOGLE_API_KEY (or other provider key)

# 3. Expand the dataset
cd dataset
python generate_dataset.py --out ./expanded
cd ..

# 4. Run the server
uvicorn server:app --host 0.0.0.0 --port 8080

# 5. (Optional) Test locally with the judge simulator
python judge_simulator.py

# 6. Generate submission.jsonl
python generate_submission.py

# 7. Quick compose test
python bot.py
```

## Tradeoffs

| Decision | Why |
|---|---|
| Trigger-kind routing over single prompt | Higher specificity + category fit per trigger type |
| Gemini 2.0 Flash as primary | Fast (<5s), cheap, good instruction-following |
| Template fallback | Never errors even without API key |
| In-memory store | Simple, fast; sufficient for 60-min test window |
| Auto-reply detection on turn 1 | Avoids wasting 2-3 turns like production Vera |

## What Would Have Helped Most

1. **Real merchant conversation history** — production Vera's actual reply rates by trigger kind to calibrate which triggers fire first in a tick
2. **Customer visit history** — more lapse segmentation (90d vs 180d vs churned) with actual recall success rates
3. **Per-city peer benchmarks** — current peer stats are city-agnostic; city-level CTR medians would sharpen the "below peer median" framing
4. **Template approval status** — knowing which WhatsApp templates are pre-approved by Meta would let the bot choose the right first-touch template
