"""
generate_submission.py — Generate submission.jsonl for the 30 canonical test pairs.

Run:
    python generate_submission.py

Reads test_pairs.json from dataset/expanded/ (or dataset/ if not expanded yet).
Writes submission.jsonl in project root.
"""

from __future__ import annotations

import json
import pathlib
import sys
import time
from typing import Optional

from dotenv import load_dotenv
load_dotenv()

from bot import compose

ROOT = pathlib.Path(__file__).parent
DATASET = ROOT / "dataset"
EXPANDED = DATASET / "expanded"


def load_dataset(base: pathlib.Path):
    """Load all context files from a dataset directory."""
    categories = {}
    merchants = {}
    customers = {}
    triggers = {}

    # Categories
    cat_dir = base / "categories"
    if cat_dir.exists():
        for f in cat_dir.glob("*.json"):
            d = json.loads(f.read_text(encoding="utf-8"))
            categories[d.get("slug", f.stem)] = d

    # Merchants (expanded individual files or seed)
    m_dir = base / "merchants"
    if m_dir.exists():
        for f in m_dir.glob("*.json"):
            d = json.loads(f.read_text(encoding="utf-8"))
            if "merchant_id" in d:
                merchants[d["merchant_id"]] = d
    if not merchants:
        seed = base / "merchants_seed.json"
        if seed.exists():
            for m in json.loads(seed.read_text(encoding="utf-8")).get("merchants", []):
                merchants[m["merchant_id"]] = m

    # Customers
    c_dir = base / "customers"
    if c_dir.exists():
        for f in c_dir.glob("*.json"):
            d = json.loads(f.read_text(encoding="utf-8"))
            if "customer_id" in d:
                customers[d["customer_id"]] = d
    if not customers:
        seed = base / "customers_seed.json"
        if seed.exists():
            for c in json.loads(seed.read_text(encoding="utf-8")).get("customers", []):
                customers[c["customer_id"]] = c

    # Triggers
    t_dir = base / "triggers"
    if t_dir.exists():
        for f in t_dir.glob("*.json"):
            d = json.loads(f.read_text(encoding="utf-8"))
            if "id" in d:
                triggers[d["id"]] = d
    if not triggers:
        seed = base / "triggers_seed.json"
        if seed.exists():
            for t in json.loads(seed.read_text(encoding="utf-8")).get("triggers", []):
                triggers[t["id"]] = t

    return categories, merchants, customers, triggers


def load_test_pairs(base: pathlib.Path) -> list:
    """Load test_pairs.json from expanded or fall back to seed triggers."""
    tp = base / "test_pairs.json"
    if tp.exists():
        return json.loads(tp.read_text(encoding="utf-8")).get("pairs", [])
    return []


def generate_pairs_from_seeds(triggers: dict, limit: int = 30) -> list:
    """Generate test pairs from seed triggers if no test_pairs.json exists."""
    pairs = []
    for i, (tid, t) in enumerate(triggers.items()):
        if i >= limit:
            break
        pairs.append({
            "test_id": f"T{i+1:02d}",
            "trigger_id": tid,
            "merchant_id": t.get("merchant_id"),
            "customer_id": t.get("customer_id"),
        })
    return pairs


def main():
    print("=== magicpin Vera — Submission Generator ===\n")

    # Prefer expanded dataset
    base = EXPANDED if EXPANDED.exists() else DATASET
    print(f"Loading dataset from: {base}")

    categories, merchants, customers, triggers = load_dataset(base)
    print(f"  Categories: {len(categories)} | Merchants: {len(merchants)} | "
          f"Customers: {len(customers)} | Triggers: {len(triggers)}")

    # Load or generate test pairs
    test_pairs = load_test_pairs(base)
    if not test_pairs:
        print("  No test_pairs.json found — generating from seed triggers")
        test_pairs = generate_pairs_from_seeds(triggers, limit=30)

    print(f"  Test pairs: {len(test_pairs)}\n")

    output_lines = []
    errors = 0

    for pair in test_pairs:
        test_id = pair.get("test_id", "T??")
        trigger_id = pair.get("trigger_id", "")
        merchant_id = pair.get("merchant_id", "")
        customer_id = pair.get("customer_id")

        print(f"[{test_id}] {trigger_id[:50]:<50}", end=" ", flush=True)

        trigger = triggers.get(trigger_id)
        merchant = merchants.get(merchant_id)

        if not trigger or not merchant:
            print(f"SKIP (trigger={bool(trigger)}, merchant={bool(merchant)})")
            errors += 1
            continue

        cat_slug = merchant.get("category_slug", "")
        category = categories.get(cat_slug)
        if not category:
            print(f"SKIP (no category '{cat_slug}')")
            errors += 1
            continue

        customer = customers.get(customer_id) if customer_id else None

        t0 = time.time()
        try:
            result = compose(category, merchant, trigger, customer)
            elapsed = time.time() - t0

            line = {
                "test_id": test_id,
                "body": result.get("body", ""),
                "cta": result.get("cta", "open_ended"),
                "send_as": result.get("send_as", "vera"),
                "suppression_key": result.get("suppression_key", trigger.get("suppression_key", "")),
                "rationale": result.get("rationale", ""),
            }
            output_lines.append(line)
            print(f"OK ({elapsed:.1f}s) — {len(line['body'])} chars")

        except Exception as e:
            elapsed = time.time() - t0
            print(f"ERROR ({elapsed:.1f}s): {e}")
            errors += 1
            
        time.sleep(4)  # Throttle to avoid free-tier rate limits

    # Write output
    out_path = ROOT / "submission.jsonl"
    with open(out_path, "w", encoding="utf-8") as f:
        for line in output_lines:
            f.write(json.dumps(line, ensure_ascii=False) + "\n")

    print(f"\n=== Done ===")
    print(f"Written {len(output_lines)} lines to {out_path}")
    if errors:
        print(f"Errors: {errors} (check above for SKIP/ERROR lines)")
    print(f"\nSubmission preview (first 3):")
    for line in output_lines[:3]:
        print(f"  [{line['test_id']}] {line['body'][:120]}...")


if __name__ == "__main__":
    main()
