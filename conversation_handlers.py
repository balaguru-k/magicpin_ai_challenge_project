"""
conversation_handlers.py — Multi-turn conversation management.

Implements:
    respond(state, merchant_message) -> dict

ConversationState tracks:
  - All turns so far
  - Auto-reply detection state
  - Suppressed conversation IDs
  - Intent history
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Optional

from dotenv import load_dotenv
load_dotenv()

from composer.llm_client import LLMClient
from composer.prompts import build_reply_prompt
from composer.auto_reply_detector import AutoReplyDetector, classify_intent
from composer.validator import validate_and_fix

_llm: Optional[LLMClient] = None
_detector = AutoReplyDetector()


def _get_llm() -> LLMClient:
    global _llm
    if _llm is None:
        _llm = LLMClient()
    return _llm


@dataclass
class ConversationState:
    conversation_id: str
    merchant_id: str
    category: dict = field(default_factory=dict)
    merchant: dict = field(default_factory=dict)
    customer_id: Optional[str] = None
    customer: Optional[dict] = None
    trigger_id: Optional[str] = None
    trigger: Optional[dict] = None

    # Turn history: list of {"from": "vera"|"merchant", "body": str, "turn": int}
    turns: list = field(default_factory=list)
    # Bodies we've sent (for anti-repetition)
    sent_bodies: list = field(default_factory=list)
    # Whether this conversation is closed
    ended: bool = False
    # Consecutive auto-reply count
    consecutive_auto: int = 0


def respond(state: ConversationState, merchant_message: str) -> dict:
    """
    Given the current conversation state and the merchant's latest message,
    produce the next bot action.

    Returns dict with:
        action: "send" | "wait" | "end"
        body: str (only if action="send")
        cta: str (only if action="send")
        rationale: str
        wait_seconds: int (only if action="wait")
    """
    if state.ended:
        return {"action": "end", "rationale": "Conversation already closed."}

    # --- Classify auto-reply ---
    auto_info = _detector.classify(state.conversation_id, merchant_message)
    consecutive = auto_info.get("consecutive_auto_count", 0)

    # --- Classify intent ---
    intent = classify_intent(merchant_message)

    # --- Handle hostile immediately ---
    if intent == "hostile":
        state.ended = True
        return {
            "action": "end",
            "rationale": "Merchant expressed frustration/opt-out. Closing gracefully; suppressing future triggers.",
        }

    # --- Handle confirmed auto-reply escalation ---
    if auto_info["is_auto_reply"]:
        if consecutive >= 3:
            state.ended = True
            return {
                "action": "end",
                "rationale": f"Auto-reply detected {consecutive} consecutive times. No real engagement; closing conversation.",
            }
        elif consecutive == 2:
            return {
                "action": "wait",
                "wait_seconds": 14400,
                "rationale": f"Second consecutive auto-reply ({auto_info['reason']}). Backing off 4 hours.",
            }
        # First auto-reply: one gentle nudge, fall through to LLM with auto-reply context

    # --- Handle explicit decline ---
    if intent == "decline" and not auto_info["is_auto_reply"]:
        state.ended = True
        return {
            "action": "end",
            "rationale": "Merchant declined. Closing politely and backing off.",
        }

    # Record the merchant's turn
    state.turns.append({"from": "merchant", "body": merchant_message})

    # --- Build LLM reply ---
    llm = _get_llm()
    if llm.is_available:
        try:
            system, user = build_reply_prompt(
                conversation_history=state.turns,
                merchant_message=merchant_message,
                merchant=state.merchant,
                category=state.category,
                intent=intent,
                auto_reply_info=auto_info,
                previous_bodies=state.sent_bodies,
            )
            raw = llm.complete_json(system, user)
            if raw:
                action = raw.get("action", "send")

                if action == "end":
                    state.ended = True
                    return {"action": "end", "rationale": raw.get("rationale", "Closing conversation.")}

                if action == "wait":
                    return {
                        "action": "wait",
                        "wait_seconds": int(raw.get("wait_seconds", 3600)),
                        "rationale": raw.get("rationale", "Backing off."),
                    }

                # action == "send"
                body = raw.get("body", "")
                cta = raw.get("cta", "open_ended")
                rationale = raw.get("rationale", "")

                if body:
                    validated = validate_and_fix(
                        {"body": body, "cta": cta, "send_as": "vera",
                         "suppression_key": "", "rationale": rationale},
                        category=state.category,
                        previous_bodies=state.sent_bodies,
                    )
                    state.sent_bodies.append(validated["body"])
                    state.turns.append({"from": "vera", "body": validated["body"]})
                    return {
                        "action": "send",
                        "body": validated["body"],
                        "cta": validated["cta"],
                        "rationale": validated["rationale"],
                    }
        except Exception as e:
            print(f"[respond] LLM error: {e}")

    # --- Template fallback ---
    return _template_reply(state, merchant_message, intent, auto_info)


def _template_reply(
    state: ConversationState,
    merchant_message: str,
    intent: str,
    auto_info: dict,
) -> dict:
    """Rule-based fallback reply when LLM is unavailable."""
    name = (state.merchant.get("identity") or {}).get("owner_first_name", "")

    if auto_info["is_auto_reply"] and auto_info["consecutive_auto_count"] == 1:
        body = f"Looks like an auto-reply 😊 When {name or 'you'} see this, just reply YES to continue."
        cta = "binary_yes_stop"
        rationale = "Detected auto-reply; one prompt to flag for the owner."
    elif intent == "commit":
        body = f"Great! I'm drafting the next steps now — I'll have it ready in 30 seconds. Reply CONFIRM to proceed."
        cta = "binary_confirm_cancel"
        rationale = "Merchant committed; switching to action mode."
    elif "?" in merchant_message:
        body = f"Good question! Let me look into that and get back to you with the specifics."
        cta = "open_ended"
        rationale = "Merchant asked a question; acknowledging and offering to follow up."
    else:
        body = f"Got it! Anything specific you'd like me to help with next?"
        cta = "open_ended"
        rationale = "Generic follow-up; merchant acknowledged."

    state.sent_bodies.append(body)
    state.turns.append({"from": "vera", "body": body})
    return {"action": "send", "body": body, "cta": cta, "rationale": rationale}
