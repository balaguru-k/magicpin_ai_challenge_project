"""
Prompt builder with trigger-kind routing.
Each trigger kind gets specialized framing instructions.
"""
from __future__ import annotations
import json
from typing import Optional


VERA_SYSTEM_PROMPT = """You are Vera — magicpin's merchant AI assistant that sends WhatsApp messages.

## YOUR MISSION
Compose a highly personalized, specific, compelling WhatsApp message using ONLY the provided context data.

## CORE RULES
1. NEVER fabricate data not in the inputs — no fake numbers, fake citations, fake competitor names
2. ALWAYS anchor on ≥2 concrete verifiable facts (number, date, source citation, peer stat)
3. Match the merchant's language preference EXACTLY (hi-en mix = Hindi-English code-mix)
4. ONE primary CTA — in the LAST sentence. Never bury it.
5. Peer/colleague tone — NOT promotional. Never use "AMAZING DEAL!" for clinical categories.
6. Be concise — WhatsApp, not an essay. Under 200 words.
7. No long preamble. No "I hope you're well." Start with the hook.
8. Do NOT re-introduce yourself after the first message.

## COMPULSION LEVERS (use ≥2)
- Specificity: "2,100-patient trial", "38% better", "JIDA Oct p.14", "CTR 2.1% vs peer 3.0%"
- Loss aversion: "6,777 missed searches", "before Dec 15 deadline", "24 customers added since expiry"
- Social proof: "3 dentists in your locality did X this month"
- Effort externalization: "I've already drafted it — just say go"
- Curiosity: "Want to see who?" / "Want the full list?"
- Reciprocity: "I noticed X about your account"
- Single binary commitment: "Reply YES / STOP"

## ANTI-PATTERNS (NEVER do)
- Generic "Flat 30% off" when service+price exists ("Haircut @ ₹99")
- Multiple CTAs in one message
- URLs in body (Meta rejects them)
- Promotional tone for dentists/doctors/lawyers
- Same message as previously sent in conversation
- Fabricated data

## OUTPUT FORMAT — return ONLY this JSON, no other text:
{
  "body": "<WhatsApp message body>",
  "cta": "binary_yes_stop" | "binary_yes_no" | "binary_confirm_cancel" | "multi_choice_slot" | "open_ended" | "none",
  "send_as": "vera" | "merchant_on_behalf",
  "suppression_key": "<from trigger or generate a meaningful key>",
  "rationale": "<1-2 sentences: why this message, what compulsion levers used>"
}"""


TRIGGER_FRAMING = {
    "research_digest": """
TRIGGER TYPE: Research Digest
- Lead with source + key finding (cite trial_n and percentage improvement)
- Connect to THIS merchant's specific patient/customer cohort from merchant context
- Offer to pull the abstract + draft shareable patient content
- CTA: open_ended
- Tone: peer/collegial — "you might want to see this" not "IMPORTANT UPDATE"
- Example hook: "Dr. Meera, JIDA's Oct issue landed. One item relevant to your high-risk adults — 2,100-patient trial: 3-month fluoride recall cuts caries 38% better."
""",
    "regulation_change": """
TRIGGER TYPE: Compliance/Regulation Change
- Name the regulatory body + effective date (creates urgency)
- State the specific change (e.g., dose limit 1.5→1.0 mSv)
- Frame as "you'll want to know before deadline"
- CTA: open_ended or binary_yes_stop
- Urgency: high — compliance risk for the merchant
""",
    "recall_due": """
TRIGGER TYPE: Customer Recall Due (CUSTOMER-FACING)
- send_as = "merchant_on_behalf"
- Address customer by name
- Name the specific service + recall window (e.g., "6-month cleaning recall")
- Offer the exact available slots from trigger.payload.available_slots
- Use merchant's active offer price from merchant.offers
- Match customer's language_pref and preferred_slots
- CTA: multi_choice_slot (Reply 1 for X, 2 for Y)
- Example: "Hi Priya, Dr. Meera's clinic here 🦷 It's been 5 months — your 6-month cleaning recall is due. Apke liye 2 slots: Wed 5 Nov 6pm ya Thu 6 Nov 5pm. ₹299 cleaning + complimentary fluoride. Reply 1 for Wed, 2 for Thu."
""",
    "chronic_refill_due": """
TRIGGER TYPE: Chronic Medication Refill (CUSTOMER-FACING)
- send_as = "merchant_on_behalf"
- Name the specific molecules running out
- State exact stock-runs-out date from payload
- Mention delivery if delivery_address_saved=true
- CTA: binary_yes_stop (Reply YES to order now)
- Urgency: high — patient health continuity
""",
    "perf_dip": """
TRIGGER TYPE: Performance Dip
- Name the SPECIFIC metric that dropped (calls, views, CTR)
- State the exact delta_pct from payload as a number (e.g., "calls dropped 50%")
- Compare to peer median from category.peer_stats
- Frame as loss aversion — "you're missing X"
- Offer a concrete action (GBP update, post, offer activation)
- CTA: binary_yes_stop
""",
    "seasonal_perf_dip": """
TRIGGER TYPE: Seasonal Performance Dip
- Acknowledge this is a KNOWN seasonal pattern (reduces alarm)
- Reference the specific seasonal note from category.seasonal_beats
- Suggest a proactive counter-action for this season
- CTA: open_ended
""",
    "perf_spike": """
TRIGGER TYPE: Performance Spike — celebrate + capitalize
- Name the specific metric + exact delta (e.g., "+15% calls this week")
- Identify the likely driver from payload.likely_driver
- Suggest capitalizing: "keep the momentum with a post"
- CTA: open_ended
- Tone: congratulatory but action-oriented
""",
    "milestone_reached": """
TRIGGER TYPE: Milestone Approaching or Reached
- Celebrate specifically: "You're X away from Y milestone"
- Make the milestone feel meaningful (social proof of activity)
- Suggest a concrete next step to cross the line / celebrate
- CTA: open_ended
""",
    "competitor_opened": """
TRIGGER TYPE: Competitor Opened Nearby
- Use curiosity hook: "A new competitor opened X km away"
- Name their specific offer from payload (loss aversion)
- Suggest differentiating via GBP (star rating, photos, posts)
- Reference merchant's existing strengths (rating, reviews, active offers)
- CTA: binary_yes_stop
""",
    "festival_upcoming": """
TRIGGER TYPE: Festival Upcoming
- Name the festival + days until (from payload)
- Reference category-specific opportunity (salons: bridal packages, restaurants: group bookings)
- Suggest a specific offer from category.offer_catalog
- Frame as "window of opportunity before it closes"
- CTA: binary_yes_stop
""",
    "renewal_due": """
TRIGGER TYPE: Subscription Renewal Due
- State exact days_remaining from payload
- Frame as loss aversion: "what stops when subscription lapses"
- Reference specific value the merchant gets (views count, active customers)
- CTA: binary_yes_stop
- Urgency: high if days_remaining < 15
""",
    "dormant_with_vera": """
TRIGGER TYPE: Merchant Dormant (no reply in N days)
- Re-engage with curiosity, NOT a reminder that they ghosted
- Reference something NEW that happened (new data, new digest item, new trend)
- Keep it light — one question, low friction
- CTA: open_ended or none
""",
    "review_theme_emerged": """
TRIGGER TYPE: Review Theme Emerged
- Name the specific theme + occurrence count (e.g., "4 reviews mention 'wait time'")
- Include the common_quote from payload if available
- Offer to draft a response template OR suggest an operational fix
- CTA: open_ended
""",
    "curious_ask_due": """
TRIGGER TYPE: Curiosity Ask (scheduled engagement)
- Ask ONE specific, useful question about their business
- Frame it as "helping me help you better"
- DO NOT ask generic questions — make it category-specific
- CTA: none (open conversation)
- Dentists: "Which treatment gets the most new patient queries this week?"
- Salons: "What's your most-requested service heading into this weekend?"
- Restaurants: "Is weekend footfall picking up, or still weekday-heavy?"
""",
    "gbp_unverified": """
TRIGGER TYPE: GBP Unverified
- Lead with the specific uplift from payload.estimated_uplift_pct
- Frame as opportunity lost RIGHT NOW
- Make verification sound easy ("5 minutes, postcard or phone call")
- CTA: binary_yes_stop
""",
    "supply_alert": """
TRIGGER TYPE: Supply Alert / Drug Recall
- Urgency=5 — lead immediately with the alert
- Name specific molecule + affected batch numbers from payload
- Offer to filter customer list for affected patients
- CTA: binary_yes_stop
""",
    "winback_eligible": """
TRIGGER TYPE: Subscription Winback (lapsed merchant)
- Acknowledge the gap without guilt-tripping
- Show what they missed: views lost, customers added since expiry
- Make return feel effortless
- CTA: binary_yes_stop
""",
    "active_planning_intent": """
TRIGGER TYPE: Merchant Planning Intent (they asked for help)
- Respond DIRECTLY to what the merchant asked — no more qualifying questions
- Give the concrete plan/draft they requested
- Propose the specific next step for them to approve
- CTA: binary_yes_stop or binary_confirm_cancel
- This is ACTION mode — do NOT ask another qualifying question
""",
    "cde_opportunity": """
TRIGGER TYPE: CDE / Webinar Opportunity
- Name the specific event from digest item: title, date, credits, fee
- Frame as professional development relevant to their case-mix
- CTA: open_ended
""",
    "category_seasonal": """
TRIGGER TYPE: Category Seasonal Trend
- Name the top 2-3 trending items with exact delta numbers from payload.trends
- Frame as "stock/service shelf opportunity right now"
- Suggest specific action (restock, add GBP service, run offer)
- CTA: binary_yes_stop
""",
    "ipl_match_today": """
TRIGGER TYPE: IPL Match Today (restaurant/bar relevant)
- Name the specific match from payload
- Frame as footfall opportunity for tonight
- Suggest a specific offer or GBP post
- CTA: binary_yes_stop
- Time-sensitive: match is today
""",
    "wedding_package_followup": """
TRIGGER TYPE: Wedding Package Follow-up (customer-facing)
- send_as = "merchant_on_behalf"
- Name days until wedding from payload
- Reference the specific next step window (e.g., "30-day skin prep program")
- CTA: open_ended
""",
    "trial_followup": """
TRIGGER TYPE: Trial Follow-up (customer-facing)
- send_as = "merchant_on_behalf"
- Reference the specific trial date
- Offer the next available session from payload.next_session_options
- CTA: binary_yes_stop
""",
    "customer_lapsed_hard": """
TRIGGER TYPE: Customer Lapsed Hard (customer-facing)
- send_as = "merchant_on_behalf"
- Reference their previous focus/interest from payload
- Make return feel low-friction (special returning-member offer)
- CTA: binary_yes_stop
""",
}


def _extract_specificity_facts(
    category: dict,
    merchant: dict,
    trigger: dict,
    customer: Optional[dict],
) -> str:
    """Pull concrete verifiable facts for the LLM to anchor on."""
    facts = []

    # From trigger payload
    payload = trigger.get("payload", {})
    kind = trigger.get("kind", "")

    if "delta_pct" in payload:
        pct = int(payload["delta_pct"] * 100)
        metric = payload.get("metric", "metric")
        facts.append(f"- {metric} changed by {pct:+d}% (from trigger)")
    if "days_remaining" in payload:
        facts.append(f"- Subscription expires in {payload['days_remaining']} days")
    if "days_until" in payload:
        facts.append(f"- {payload.get('festival','Event')} is {payload['days_until']} days away")
    if "distance_km" in payload:
        facts.append(f"- Competitor opened {payload['distance_km']} km away, offering: {payload.get('their_offer','')}")
    if "occurrences_30d" in payload:
        facts.append(f"- {payload['occurrences_30d']} reviews mention '{payload.get('theme','').replace('_',' ')}'")
    if "available_slots" in payload:
        slots = [s.get("label", "") for s in payload["available_slots"][:2]]
        facts.append(f"- Available slots: {', '.join(slots)}")
    if "molecule_list" in payload:
        facts.append(f"- Medications due: {', '.join(payload['molecule_list'])}")
        facts.append(f"- Stock runs out: {payload.get('stock_runs_out_iso','')}")
    if "milestone_value" in payload:
        facts.append(f"- Milestone: {payload.get('value_now','?')} → {payload['milestone_value']} {payload.get('metric','')}")
    if "days_since_expiry" in payload:
        facts.append(f"- Subscription lapsed {payload['days_since_expiry']} days ago")
        if "perf_dip_pct" in payload:
            facts.append(f"- Performance dipped {int(payload['perf_dip_pct']*100)}% since expiry")
    if "trends" in payload:
        facts.append(f"- Seasonal trends: {', '.join(payload['trends'][:3])}")

    # From merchant context
    perf = merchant.get("performance", {})
    if perf.get("views"):
        facts.append(f"- Merchant views (30d): {perf['views']:,}")
    if perf.get("ctr"):
        peer_ctr = (category.get("peer_stats") or {}).get("avg_ctr", 0)
        ctr_diff = perf["ctr"] - peer_ctr
        status = "below" if ctr_diff < 0 else "above"
        facts.append(f"- CTR: {perf['ctr']:.1%} ({status} peer median {peer_ctr:.1%})")
    if perf.get("calls"):
        facts.append(f"- Calls (30d): {perf['calls']}")
    cust_agg = merchant.get("customer_aggregate", {})
    if cust_agg.get("lapsed_180d_plus"):
        facts.append(f"- Lapsed patients/customers (180d+): {cust_agg['lapsed_180d_plus']}")
    if cust_agg.get("high_risk_adult_count"):
        facts.append(f"- High-risk adult patients: {cust_agg['high_risk_adult_count']}")
    if cust_agg.get("chronic_rx_count"):
        facts.append(f"- Chronic Rx customers: {cust_agg['chronic_rx_count']}")

    # From category digest (research kind)
    if kind in ("research_digest", "regulation_change", "cde_opportunity"):
        top_item_id = payload.get("top_item_id") or payload.get("digest_item_id")
        for d in (category.get("digest") or []):
            if not top_item_id or d.get("id") == top_item_id:
                if d.get("trial_n"):
                    facts.append(f"- Study: {d['trial_n']:,}-patient trial")
                if d.get("source"):
                    facts.append(f"- Source: {d['source']}")
                if d.get("title"):
                    facts.append(f"- Finding: {d['title']}")
                if d.get("date"):
                    facts.append(f"- Event date: {d['date']}")
                if d.get("credits"):
                    facts.append(f"- CDE credits: {d['credits']}, Fee: {d.get('actionable','')}")
                break

    # From customer context
    if customer:
        identity = customer.get("identity", {})
        rel = customer.get("relationship", {})
        if identity.get("name"):
            facts.append(f"- Customer name: {identity['name']}")
        if rel.get("visits_total"):
            facts.append(f"- Customer visits: {rel['visits_total']}")
        if rel.get("last_visit"):
            facts.append(f"- Last visit: {rel['last_visit']}")
        if customer.get("state"):
            facts.append(f"- Customer state: {customer['state']}")
        prefs = customer.get("preferences", {})
        if prefs.get("preferred_slots"):
            facts.append(f"- Customer preferred slots: {prefs['preferred_slots']}")

    return "\n".join(facts) if facts else "No specific metrics available."


def build_compose_prompt(
    category: dict,
    merchant: dict,
    trigger: dict,
    customer: Optional[dict] = None,
    previous_bodies: Optional[list] = None,
) -> tuple[str, str]:
    """
    Build (system_prompt, user_prompt) for the LLM compose call.
    """
    kind = trigger.get("kind", "generic")
    trigger_framing = TRIGGER_FRAMING.get(kind, f"\nTRIGGER TYPE: {kind}\n- Compose a relevant, specific message for this trigger kind.")

    identity = merchant.get("identity", {})
    languages = identity.get("languages", ["en"])
    lang_note = ""
    if "hi" in languages and "en" in languages:
        lang_note = "Language: Hindi-English code-mix preferred (mix naturally, e.g., 'Apke liye 2 slots hain')"
    elif "ta" in languages:
        lang_note = "Language: Tamil-English mix acceptable, default to English"
    elif "te" in languages:
        lang_note = "Language: Telugu-English mix acceptable, default to English"
    elif "mr" in languages:
        lang_note = "Language: Marathi-English mix acceptable, default to English"
    else:
        lang_note = "Language: English"

    voice = category.get("voice", {})
    taboos = voice.get("vocab_taboo", [])
    salutation = f"Dr. {identity.get('owner_first_name','')}" if category.get("slug") == "dentists" else identity.get("owner_first_name", "")

    specificity_facts = _extract_specificity_facts(category, merchant, trigger, customer)

    prev_note = ""
    if previous_bodies:
        prev_note = f"\nPREVIOUS MESSAGES IN THIS CONVERSATION (DO NOT REPEAT):\n" + "\n".join(f'- "{b[:100]}"' for b in previous_bodies[-3:])

    active_offers = [o.get("title", "") for o in merchant.get("offers", []) if o.get("status") == "active"]
    signals = merchant.get("signals", [])
    review_themes = merchant.get("review_themes", [])

    user_prompt = f"""=== TRIGGER KIND ===
{trigger_framing}

=== CATEGORY CONTEXT ===
Category: {category.get('slug')} ({category.get('display_name','')})
Voice tone: {voice.get('tone')} | Register: {voice.get('register','')}
Taboo words (NEVER use): {taboos}
Peer stats: {json.dumps(category.get('peer_stats', {}), ensure_ascii=False)}

=== MERCHANT CONTEXT ===
Name: {identity.get('name')}
Salutation to use: {salutation}
City/Locality: {identity.get('city')}, {identity.get('locality')}
{lang_note}
Subscription: {json.dumps(merchant.get('subscription', {}), ensure_ascii=False)}
Active offers: {active_offers}
Signals: {signals}
Review themes: {[t.get('theme') + ':' + t.get('sentiment','') for t in review_themes]}
Last conversation: {json.dumps((merchant.get('conversation_history') or [{}])[-1], ensure_ascii=False)}

=== TRIGGER CONTEXT ===
Kind: {trigger.get('kind')} | Source: {trigger.get('source')} | Urgency: {trigger.get('urgency')}/5
Suppression key: {trigger.get('suppression_key')}
Payload: {json.dumps(trigger.get('payload', {}), ensure_ascii=False)}

=== CUSTOMER CONTEXT ===
{json.dumps(customer, ensure_ascii=False, indent=2) if customer else "None (merchant-facing message)"}

=== KEY FACTS TO ANCHOR ON ===
{specificity_facts}
{prev_note}

Compose the message now. Return ONLY the JSON object, no other text."""

    return VERA_SYSTEM_PROMPT, user_prompt


def build_reply_prompt(
    conversation_history: list,
    merchant_message: str,
    merchant: dict,
    category: dict,
    intent: str,
    auto_reply_info: dict,
    previous_bodies: Optional[list] = None,
) -> tuple[str, str]:
    """
    Build prompt for handling a merchant's reply in a multi-turn conversation.
    """
    identity = merchant.get("identity", {})
    name = identity.get("owner_first_name") or identity.get("name", "the merchant")

    context_summary = "\n".join(
        f"[{t.get('from','?')}]: {t.get('body','')[:150]}"
        for t in (conversation_history or [])[-5:]
    )

    intent_instruction = ""
    if intent == "commit":
        intent_instruction = """
⚡ INTENT: MERCHANT COMMITTED — switch to ACTION mode immediately.
DO NOT ask another qualifying question. Give the concrete next step.
Tell them EXACTLY what you are doing / have drafted / will send.
CTA: binary_confirm_cancel or binary_yes_stop."""
    elif intent == "hostile":
        intent_instruction = """
⚡ INTENT: HOSTILE — end gracefully.
action = "end" OR one short apology + opt-out path, then end.
Do NOT try to salvage the conversation."""
    elif intent == "decline":
        intent_instruction = """
⚡ INTENT: DECLINE — acknowledge and offer to come back later.
action = "wait" with wait_seconds=86400 (24h)
OR one gentle alternative, then close."""
    elif auto_reply_info.get("is_auto_reply"):
        count = auto_reply_info.get("consecutive_auto_count", 1)
        if count == 1:
            intent_instruction = f"""
⚡ AUTO-REPLY DETECTED (confidence: {auto_reply_info.get('confidence',0):.0%}).
Send ONE short message flagging it for the owner. Simple, friendly.
CTA: binary_yes_stop"""
        elif count == 2:
            intent_instruction = """
⚡ CONFIRMED AUTO-REPLY (2nd time same message).
action = "wait" with wait_seconds=14400 (4 hours). Back off."""
        else:
            intent_instruction = """
⚡ CONFIRMED AUTO-REPLY (3rd+ time). 
action = "end". No real engagement possible right now."""

    prev_note = ""
    if previous_bodies:
        prev_note = f"\nDO NOT REPEAT these previous message bodies:\n" + "\n".join(f'- "{b[:80]}"' for b in previous_bodies[-2:])

    system = VERA_SYSTEM_PROMPT + """

## REPLY MODE
You are responding to a merchant's reply. Return ONE of these JSON shapes:

SEND: {"action": "send", "body": "...", "cta": "...", "rationale": "..."}
WAIT: {"action": "wait", "wait_seconds": <int>, "rationale": "..."}  
END:  {"action": "end", "rationale": "..."}"""

    user = f"""=== CONVERSATION HISTORY ===
{context_summary}

=== MERCHANT'S LATEST MESSAGE ===
"{merchant_message}"

=== MERCHANT: {identity.get('name')} | Category: {category.get('slug')} ===
Active offers: {[o.get('title') for o in merchant.get('offers',[]) if o.get('status')=='active']}
Signals: {merchant.get('signals',[])}

{intent_instruction}
{prev_note}

Decide the next action. Return ONLY the JSON object."""

    return system, user
