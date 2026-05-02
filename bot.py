"""
bot.py — Standalone compose() function.

Entry point for the challenge submission.
This function takes the 4 context dicts and returns a composed message dict.

Usage:
    from bot import compose
    result = compose(category, merchant, trigger, customer)
"""

from __future__ import annotations

import os
from typing import Optional

from dotenv import load_dotenv
load_dotenv()

from composer.llm_client import LLMClient
from composer.prompts import build_compose_prompt
from composer.validator import validate_and_fix, template_compose_fallback

# Singleton LLM client (initialized once)
_llm: Optional[LLMClient] = None


def _get_llm() -> LLMClient:
    global _llm
    if _llm is None:
        _llm = LLMClient()
    return _llm


def compose(
    category: dict,
    merchant: dict,
    trigger: dict,
    customer: dict | None = None,
    previous_bodies: list | None = None,
) -> dict:
    """
    Compose a WhatsApp message for Vera.

    Args:
        category:  CategoryContext dict (from dataset/categories/*.json)
        merchant:  MerchantContext dict (from dataset/merchants/*.json)
        trigger:   TriggerContext dict  (from dataset/triggers/*.json)
        customer:  CustomerContext dict (from dataset/customers/*.json) or None

    Returns:
        dict with keys: body, cta, send_as, suppression_key, rationale
    """
    llm = _get_llm()

    # Try LLM composition first
    if llm.is_available:
        try:
            system, user = build_compose_prompt(
                category=category,
                merchant=merchant,
                trigger=trigger,
                customer=customer,
                previous_bodies=previous_bodies,
            )
            raw = llm.complete_json(system, user)
            if raw and raw.get("body"):
                return validate_and_fix(raw, category=category, previous_bodies=previous_bodies)
        except Exception as e:
            print(f"[compose] LLM failed: {e}. Falling back to template.")

    # Fallback to template-based composition
    return template_compose_fallback(category, merchant, trigger, customer)


# ---------------------------------------------------------------------------
# Direct run: quick test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import json, pathlib

    dataset = pathlib.Path(__file__).parent / "dataset"

    # Load dentists category
    cat_path = dataset / "categories" / "dentists.json"
    with open(cat_path) as f:
        category = json.load(f)

    # Load Dr. Meera merchant
    import json as _json
    with open(dataset / "merchants_seed.json") as f:
        merchants = {m["merchant_id"]: m for m in _json.load(f)["merchants"]}
    merchant = merchants["m_001_drmeera_dentist_delhi"]

    # Load trigger
    with open(dataset / "triggers_seed.json") as f:
        triggers = {t["id"]: t for t in _json.load(f)["triggers"]}
    trigger = triggers["trg_001_research_digest_dentists"]

    result = compose(category, merchant, trigger, customer=None)
    print("\n=== COMPOSED MESSAGE ===")
    print(json.dumps(result, indent=2, ensure_ascii=False))
