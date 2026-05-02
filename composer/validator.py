"""
Output validation and repair for composed messages.

Validates:
  1. Required fields present (body, cta, send_as, suppression_key, rationale)
  2. body is non-empty
  3. cta is a valid value
  4. send_as is valid
  5. No taboo words for the category
  6. No URLs in body (Meta would reject)
  7. No repetition of a previous body in the same conversation

Also provides a simple template fallback composer
for when the LLM is unavailable.
"""

from __future__ import annotations

import re
from typing import Optional


VALID_CTA = frozenset({
    "binary_yes_stop",
    "binary_yes_no",
    "binary_confirm_cancel",
    "multi_choice_slot",
    "open_ended",
    "none",
})

VALID_SEND_AS = frozenset({"vera", "merchant_on_behalf"})

_URL_PATTERN = re.compile(r"https?://\S+", re.IGNORECASE)


def validate_and_fix(
    raw: dict,
    category: Optional[dict] = None,
    previous_bodies: Optional[list] = None,
) -> dict:
    """
    Validate and repair a composed message dict.

    Args:
        raw: The raw dict from LLM output
        category: Category context (for taboo checking)
        previous_bodies: List of previously sent body strings in this conversation

    Returns:
        Cleaned + validated dict. Adds "validation_warnings" key if issues found.
    """
    warnings = []
    result = dict(raw)

    # 1. Ensure all required keys exist
    for key in ("body", "cta", "send_as", "suppression_key", "rationale"):
        if key not in result:
            result[key] = _default_value(key)
            warnings.append(f"Missing '{key}' — filled with default")

    # 2. body must be non-empty string
    body = str(result.get("body", "")).strip()
    if not body:
        body = "Hi, I noticed something about your account I wanted to share. Want to take a look?"
        warnings.append("Empty body — replaced with fallback")
    result["body"] = body

    # 3. cta must be valid
    cta = str(result.get("cta", "open_ended")).lower().strip()
    if cta not in VALID_CTA:
        # Try to normalize
        if "yes" in cta and "stop" in cta:
            cta = "binary_yes_stop"
        elif "yes" in cta or "no" in cta:
            cta = "binary_yes_no"
        elif "slot" in cta or "choice" in cta:
            cta = "multi_choice_slot"
        elif "none" in cta or cta == "":
            cta = "none"
        else:
            cta = "open_ended"
        warnings.append(f"Invalid cta normalized to '{cta}'")
    result["cta"] = cta

    # 4. send_as must be valid
    send_as = str(result.get("send_as", "vera")).lower().strip()
    if send_as not in VALID_SEND_AS:
        send_as = "vera"
        warnings.append("Invalid send_as → defaulted to 'vera'")
    result["send_as"] = send_as

    # 5. Check for URLs (Meta rejects them in WhatsApp templates)
    url_matches = _URL_PATTERN.findall(body)
    if url_matches:
        body = _URL_PATTERN.sub("", body).strip()
        # Clean up any trailing punctuation artifacts
        body = re.sub(r"\s{2,}", " ", body)
        result["body"] = body
        warnings.append(f"Removed {len(url_matches)} URL(s) from body")

    # 6. Check for taboo words from category voice profile
    if category:
        taboos = (category.get("voice") or {}).get("vocab_taboo", [])
        for taboo in taboos:
            if re.search(r"\b" + re.escape(taboo) + r"\b", body, re.IGNORECASE):
                warnings.append(f"Taboo word detected: '{taboo}'")

    # 7. Anti-repetition check
    if previous_bodies:
        for prev in previous_bodies:
            if prev.strip() == body.strip():
                warnings.append("BODY IS IDENTICAL TO A PREVIOUS MESSAGE — anti-repetition penalty risk")
                break

    # 8. Ensure suppression_key is a non-empty string
    sk = str(result.get("suppression_key", "")).strip()
    if not sk:
        result["suppression_key"] = "auto:" + str(hash(body))[:8]
        warnings.append("Empty suppression_key — generated from body hash")

    # 9. Ensure rationale is non-empty
    if not str(result.get("rationale", "")).strip():
        result["rationale"] = "Composed from 4-context framework."
        warnings.append("Empty rationale — filled with default")

    if warnings:
        result["validation_warnings"] = warnings

    return result


def _default_value(key: str):
    defaults = {
        "body": "",
        "cta": "open_ended",
        "send_as": "vera",
        "suppression_key": "",
        "rationale": "",
    }
    return defaults.get(key, "")


# ---------------------------------------------------------------------------
# Template fallback — used when no LLM is available
# ---------------------------------------------------------------------------

def template_compose_fallback(
    category: dict,
    merchant: dict,
    trigger: dict,
    customer: Optional[dict] = None,
) -> dict:
    """
    Rule-based fallback composer. Produces a reasonable message
    without calling any LLM. Scores lower than LLM output but never errors.
    """
    identity = merchant.get("identity", {})
    name = identity.get("owner_first_name") or identity.get("name", "there")
    cat_slug = category.get("slug", "business")
    kind = trigger.get("kind", "generic")
    payload = trigger.get("payload", {})
    suppression_key = trigger.get("suppression_key", f"fallback:{kind}")

    perf = merchant.get("performance", {})
    views = perf.get("views", 0)
    ctr = perf.get("ctr", 0)
    peer_ctr = (category.get("peer_stats") or {}).get("avg_ctr", 0.03)

    # Customer-facing
    if customer and trigger.get("scope") == "customer":
        cust_name = (customer.get("identity") or {}).get("name", "")
        merchant_name = identity.get("name", "us")
        slots = payload.get("available_slots", [])
        slot_text = ""
        if slots:
            slot_labels = [s.get("label", "") for s in slots[:2]]
            slot_text = " or ".join(slot_labels)
        service_due = payload.get("service_due", "your appointment")
        body = (
            f"Hi {cust_name}, {merchant_name} here. "
            f"It's time for {service_due.replace('_', ' ')}. "
        )
        if slot_text:
            body += f"We have slots available: {slot_text}. Reply 1 for first slot or 2 for second."
            cta = "multi_choice_slot"
        else:
            body += "Reply YES to book your next visit."
            cta = "binary_yes_stop"
        return validate_and_fix({
            "body": body,
            "cta": cta,
            "send_as": "merchant_on_behalf",
            "suppression_key": suppression_key,
            "rationale": f"Template fallback for {kind} customer trigger",
        })

    # Merchant-facing by kind
    body = _merchant_template(name, kind, payload, views, ctr, peer_ctr, category, merchant)
    cta = _cta_for_kind(kind)

    return validate_and_fix({
        "body": body,
        "cta": cta,
        "send_as": "vera",
        "suppression_key": suppression_key,
        "rationale": f"Template fallback for {kind} merchant trigger",
    })


def _merchant_template(
    name: str, kind: str, payload: dict,
    views: int, ctr: float, peer_ctr: float,
    category: dict, merchant: dict,
) -> str:
    digest = (category.get("digest") or [{}])[0]
    top_offer = _first_active_offer(merchant)
    peer_stats = category.get("peer_stats") or {}

    templates = {
        "research_digest": (
            f"{name}, {digest.get('source', 'this week')} has a relevant item — "
            f"'{digest.get('title', 'new research')}'. "
            f"Want me to pull the summary and draft a patient message you can share?"
        ),
        "perf_dip": (
            f"{name}, your calls dropped {abs(int(payload.get('delta_pct', 0) * 100))}% this week "
            f"vs your {payload.get('vs_baseline', 'usual')} average. "
            f"Peer median CTR is {peer_ctr:.1%}; you're at {ctr:.1%}. "
            f"Want me to update your Google profile to close the gap?"
        ),
        "perf_spike": (
            f"{name}, your {payload.get('metric', 'views')} jumped "
            f"{int(payload.get('delta_pct', 0) * 100)}% this week — great momentum. "
            f"Want me to add a Google post to keep it going?"
        ),
        "renewal_due": (
            f"{name}, your Pro plan expires in {payload.get('days_remaining', '?')} days. "
            f"Renewing keeps your profile active and your {views:,} monthly views flowing. "
            f"Reply YES to renew now."
        ),
        "competitor_opened": (
            f"{name}, a new {category.get('slug', 'competitor')} opened "
            f"{payload.get('distance_km', '?')} km away. "
            f"Want me to boost your Google profile to stay ahead?"
        ),
        "festival_upcoming": (
            f"{name}, {payload.get('festival', 'the upcoming festival')} is in "
            f"{payload.get('days_until', '?')} days. "
            f"Want me to draft a festive offer post for your profile?"
        ),
        "review_theme_emerged": (
            f"{name}, {payload.get('occurrences_30d', '?')} reviews this month mention "
            f"'{payload.get('theme', 'a pattern').replace('_', ' ')}'. "
            f"Want me to draft a response template?"
        ),
        "milestone_reached": (
            f"{name}, you're close to {payload.get('milestone_value', '?')} {payload.get('metric', 'reviews')} "
            f"(currently at {payload.get('value_now', '?')}). "
            f"Want me to add a post to get you there faster?"
        ),
        "dormant_with_vera": (
            f"{name}, it's been {payload.get('days_since_last_merchant_message', '?')} days — "
            f"quick update: your profile has had {views:,} views. "
            f"Anything you'd like to update or ask about?"
        ),
        "curious_ask_due": (
            f"{name}, quick question — what's the most-asked service or product from customers this week? "
            f"Helps me target your Google posts better."
        ),
        "gbp_unverified": (
            f"{name}, your Google profile isn't verified yet — verified profiles get up to "
            f"{int(payload.get('estimated_uplift_pct', 0.30) * 100)}% more views. "
            f"Verification takes 5 min. Want me to start the process?"
        ),
        "regulation_change": (
            f"{name}, important compliance update from your regulatory body: "
            f"'{payload.get('title', 'new regulation')}'. Deadline: {payload.get('deadline_iso', 'soon')}. "
            f"Want the full details?"
        ),
        "supply_alert": (
            f"{name}, supply alert: {payload.get('molecule', 'a product')} "
            f"batches {', '.join(payload.get('affected_batches', []))} flagged. "
            f"Want me to filter your customer list for affected refills?"
        ),
        "active_planning_intent": (
            f"{name}, I've drafted a plan for {payload.get('intent_topic', 'your idea').replace('_', ' ')}. "
            f"Want me to send the full proposal?"
        ),
    }

    fallback = (
        f"{name}, I have an update relevant to your {category.get('slug', 'business')}. "
        f"Want me to share the details?"
    )
    return templates.get(kind, fallback)


def _cta_for_kind(kind: str) -> str:
    binary_kinds = {
        "renewal_due", "perf_dip", "competitor_opened", "gbp_unverified",
        "supply_alert", "winback_eligible", "regulation_change",
    }
    none_kinds = {"curious_ask_due"}
    if kind in binary_kinds:
        return "binary_yes_stop"
    if kind in none_kinds:
        return "none"
    return "open_ended"


def _first_active_offer(merchant: dict) -> str:
    for offer in merchant.get("offers", []):
        if offer.get("status") == "active":
            return offer.get("title", "")
    return ""
