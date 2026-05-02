"""
server.py — FastAPI HTTP server exposing the 5 required endpoints.

Endpoints:
  GET  /v1/healthz    — liveness probe
  GET  /v1/metadata   — bot identity
  POST /v1/context    — receive context push
  POST /v1/tick       — periodic wake-up; bot initiates
  POST /v1/reply      — receive merchant/customer reply
  POST /v1/teardown   — wipe state (optional)

Run:
  uvicorn server:app --host 0.0.0.0 --port 8080 --reload
"""

from __future__ import annotations

import os
import time
import uuid
from datetime import datetime, timezone
from threading import Lock
from typing import Any, Optional

from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from store.context_store import ContextStore
from bot import compose, _get_llm
from conversation_handlers import ConversationState, respond
from composer.auto_reply_detector import AutoReplyDetector

# ---------------------------------------------------------------------------
# App + shared state
# ---------------------------------------------------------------------------

app = FastAPI(title="Vera Bot — magicpin AI Challenge", version="1.0.0")
START_TIME = time.time()

store = ContextStore()
detector = AutoReplyDetector()

# conversation_id → ConversationState
conversations: dict[str, ConversationState] = {}
conv_lock = Lock()

# Suppressed suppression_keys (already sent, don't resend)
sent_suppression_keys: set[str] = set()
suppression_lock = Lock()

# Closed conversation IDs (ended; skip in tick)
closed_conversations: set[str] = set()


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------

class ContextBody(BaseModel):
    scope: str
    context_id: str
    version: int
    payload: dict[str, Any]
    delivered_at: str = ""


class TickBody(BaseModel):
    now: str
    available_triggers: list[str] = []


class ReplyBody(BaseModel):
    conversation_id: str
    merchant_id: Optional[str] = None
    customer_id: Optional[str] = None
    from_role: str
    message: str
    received_at: str = ""
    turn_number: int = 1


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/v1/healthz")
async def healthz():
    return {
        "status": "ok",
        "uptime_seconds": int(time.time() - START_TIME),
        "contexts_loaded": store.counts(),
    }


@app.get("/v1/metadata")
async def metadata():
    llm = _get_llm()
    return {
        "team_name": os.getenv("TEAM_NAME", "Vera AI"),
        "team_members": os.getenv("TEAM_MEMBERS", "Builder").split(","),
        "model": llm.provider_name,
        "approach": (
            "4-context composer with trigger-kind routing, specificity extraction, "
            "auto-reply detection, and multi-turn intent transition handling"
        ),
        "contact_email": os.getenv("CONTACT_EMAIL", "team@example.com"),
        "version": "1.0.0",
        "submitted_at": datetime.now(timezone.utc).isoformat(),
    }


@app.post("/v1/context")
async def push_context(body: ContextBody):
    result = store.put(
        scope=body.scope,
        context_id=body.context_id,
        version=body.version,
        payload=body.payload,
    )
    if result.get("accepted") is False and result.get("reason") == "stale_version":
        return JSONResponse(status_code=409, content=result)
    if result.get("accepted") is False:
        return JSONResponse(status_code=400, content=result)
    return result


@app.post("/v1/tick")
async def tick(body: TickBody):
    tick_start = time.time()
    actions = []

    for trigger_id in body.available_triggers:
        # STRICT 30s TIMEOUT DEFENSE: Break if we exceed 25 seconds
        if time.time() - tick_start > 25.0:
            print("[tick] 25s time budget exhausted; returning early to avoid timeout.")
            break
        # Check suppression first
        trigger = store.get_trigger(trigger_id)
        if not trigger:
            continue

        sk = trigger.get("suppression_key", "")
        with suppression_lock:
            if sk and sk in sent_suppression_keys:
                continue

        # Check expiry
        expires_at = trigger.get("expires_at", "")
        if expires_at:
            try:
                exp = datetime.fromisoformat(expires_at.replace("Z", "+00:00"))
                if exp < datetime.now(timezone.utc):
                    continue
            except Exception:
                pass

        merchant_id = trigger.get("merchant_id")
        customer_id = trigger.get("customer_id")
        if not merchant_id:
            continue

        merchant = store.get_merchant(merchant_id)
        if not merchant:
            continue

        cat_slug = merchant.get("category_slug") or merchant.get("slug")
        category = store.get_category(cat_slug) if cat_slug else None
        if not category:
            continue

        customer = store.get_customer(customer_id) if customer_id else None

        # Skip merchants with no active subscription unless it's a winback trigger
        sub = merchant.get("subscription", {})
        if sub.get("status") == "expired" and trigger.get("kind") not in (
            "winback_eligible", "dormant_with_vera", "renewal_due"
        ):
            continue

        # Generate conversation ID
        conv_id = f"conv_{merchant_id}_{trigger_id}"
        with conv_lock:
            if conv_id in closed_conversations:
                continue

        try:
            result = compose(
                category=category,
                merchant=merchant,
                trigger=trigger,
                customer=customer,
            )
        except Exception as e:
            print(f"[tick] compose failed for {trigger_id}: {e}")
            continue

        body_text = result.get("body", "")
        if not body_text:
            continue

        # Determine template name from trigger kind
        kind = trigger.get("kind", "generic")
        send_as = result.get("send_as", "vera")
        template_name = f"vera_{kind}_v1" if send_as == "vera" else f"merchant_{kind}_v1"

        identity = merchant.get("identity", {})
        merchant_name = identity.get("owner_first_name") or identity.get("name", "")

        action = {
            "conversation_id": conv_id,
            "merchant_id": merchant_id,
            "customer_id": customer_id,
            "send_as": send_as,
            "trigger_id": trigger_id,
            "template_name": template_name,
            "template_params": [merchant_name, body_text[:100], ""],
            "body": body_text,
            "cta": result.get("cta", "open_ended"),
            "suppression_key": result.get("suppression_key", sk),
            "rationale": result.get("rationale", ""),
        }
        actions.append(action)

        # Track suppression
        actual_sk = result.get("suppression_key") or sk
        if actual_sk:
            with suppression_lock:
                sent_suppression_keys.add(actual_sk)

        # Create conversation state
        with conv_lock:
            if conv_id not in conversations:
                state = ConversationState(
                    conversation_id=conv_id,
                    merchant_id=merchant_id,
                    category=category,
                    merchant=merchant,
                    customer_id=customer_id,
                    customer=customer,
                    trigger_id=trigger_id,
                    trigger=trigger,
                )
                state.sent_bodies.append(body_text)
                state.turns.append({"from": "vera", "body": body_text})
                conversations[conv_id] = state

        # Cap at 20 actions per tick
        if len(actions) >= 20:
            break

    return {"actions": actions}


@app.post("/v1/reply")
async def reply(body: ReplyBody):
    conv_id = body.conversation_id
    merchant_id = body.merchant_id or ""
    message = body.message

    # Get or create conversation state
    with conv_lock:
        state = conversations.get(conv_id)
        if state is None:
            # Unknown conversation: build minimal state from store
            merchant = store.get_merchant(merchant_id) if merchant_id else {}
            cat_slug = (merchant or {}).get("category_slug", "")
            category = store.get_category(cat_slug) if cat_slug else {}
            state = ConversationState(
                conversation_id=conv_id,
                merchant_id=merchant_id,
                category=category or {},
                merchant=merchant or {},
            )
            conversations[conv_id] = state

        if state.ended or conv_id in closed_conversations:
            return {"action": "end", "rationale": "Conversation already closed."}

    result = respond(state, message)

    if result.get("action") == "end":
        with conv_lock:
            closed_conversations.add(conv_id)
            state.ended = True

    return result


@app.post("/v1/teardown")
async def teardown():
    """Wipe all state at end of test."""
    store.teardown()
    detector.clear()
    with conv_lock:
        conversations.clear()
        closed_conversations.clear()
    with suppression_lock:
        sent_suppression_keys.clear()
    return {"status": "ok", "message": "State wiped."}


# ---------------------------------------------------------------------------
# Run directly
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", "8080"))
    uvicorn.run("server:app", host="0.0.0.0", port=port, reload=False)
