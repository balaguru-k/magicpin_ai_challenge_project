"""
Auto-reply detector for WhatsApp Business canned messages.

Detection strategy:
  1. Pattern matching against known auto-reply phrases
  2. Exact message repetition tracking per conversation
  3. Structural analysis (third-person formal phrasing)

Per the challenge brief:
  - Production Vera detects auto-replies but wastes 2-3 turns
  - Same message verbatim 3+ times = confirmed auto-reply
  - Our approach: detect on turn 1 with high confidence patterns,
    confirm on turn 2 via repetition
"""

from __future__ import annotations

import re
from collections import defaultdict
from threading import Lock
from typing import Dict, List, Tuple


# ---------------------------------------------------------------------------
# Phrase patterns that strongly signal a WhatsApp Business auto-reply
# ---------------------------------------------------------------------------

_STRONG_PATTERNS = [
    # Standard thank-you auto-replies
    r"thank you for (contacting|reaching out|messaging|your (message|inquiry|query))",
    r"thanks for (contacting|reaching out|messaging|getting in touch)",
    # Away / busy messages
    r"i am (currently )?(away|unavailable|out of (the )?office|not available|busy)",
    r"we are (currently )?(closed|away|unavailable|busy)",
    r"(our )?(team|staff|we) (will|shall) (get back|respond|reply|contact) (to you )?(shortly|soon|as soon as possible|asap)",
    # Automated message declarations
    r"this is an (automated|auto(matic)?)\s+((message|reply|response)|assistant)",
    r"i am (an )?automated (message|reply|assistant|bot|system)",
    # Forward-to-team patterns
    r"(pass|forward|convey|share) (your|this) (message|query|inquiry|request|feedback) (to |with )?(our )?(team|manager|owner|staff)",
    r"bring.{0,20}(to (the )?attention of|to our team)",
    r"(inform|let).{0,20}(team|manager|owner)",
    # Generic business auto-reply endings
    r"(business hours|working hours|office hours).*?(am|pm)",
    r"(please|kindly) (leave|send|drop).{0,30}(message|detail|number|query)",
    # Hindi patterns
    r"aapki jaankari ke liye",
    r"team tak pahunch",
    r"main ek automated",
    r"automated assistant",
    r"aapki madad ke liye shukriya",
]

_COMPILED_PATTERNS = [
    re.compile(p, re.IGNORECASE | re.UNICODE) for p in _STRONG_PATTERNS
]

# Softer patterns — individually weak, but contribute to score
_SOFT_PATTERNS = [
    r"\bthanks?\b",
    r"\bteam\b",
    r"\bshortly\b",
    r"\bsoon\b",
    r"\brespond\b",
    r"\bcontacting\b",
    r"\bautomated\b",
    r"\bavailable\b",
]
_SOFT_COMPILED = [re.compile(p, re.IGNORECASE) for p in _SOFT_PATTERNS]


def _strong_match_count(text: str) -> int:
    return sum(1 for p in _COMPILED_PATTERNS if p.search(text))


def _soft_score(text: str) -> int:
    return sum(1 for p in _SOFT_COMPILED if p.search(text))


def _is_third_person_formal(text: str) -> bool:
    """Detect third-person structure: 'Our team will...' 'The clinic will...'"""
    return bool(re.search(
        r"\b(our|the)\s+(team|clinic|salon|restaurant|gym|store|pharmacy|staff|office)\b",
        text, re.IGNORECASE,
    ))


class AutoReplyDetector:
    """
    Stateful detector that tracks per-conversation message history
    to identify WhatsApp Business auto-replies.
    """

    def __init__(self) -> None:
        self._lock = Lock()
        # conv_id → list of (message, is_auto_reply)
        self._history: Dict[str, List[Tuple[str, bool]]] = defaultdict(list)

    def classify(self, conversation_id: str, message: str) -> dict:
        """
        Classify a merchant/customer message as auto-reply or genuine.

        Returns:
            {
                "is_auto_reply": bool,
                "confidence": float,       # 0.0–1.0
                "reason": str,
                "consecutive_auto_count": int,  # how many in a row so far
            }
        """
        text = message.strip()

        # --- Pattern-based detection ---
        strong_hits = _strong_match_count(text)
        soft_hits = _soft_score(text)
        third_person = _is_third_person_formal(text)

        # Confidence from patterns
        if strong_hits >= 2:
            confidence = 0.97
            reason = f"Matched {strong_hits} strong auto-reply patterns"
        elif strong_hits == 1 and third_person:
            confidence = 0.90
            reason = "Strong pattern + third-person formal structure"
        elif strong_hits == 1:
            confidence = 0.75
            reason = "Matched 1 strong auto-reply pattern"
        elif soft_hits >= 4 and third_person:
            confidence = 0.65
            reason = f"Multiple soft signals ({soft_hits}) + third-person structure"
        else:
            confidence = max(0.0, soft_hits * 0.05)
            reason = "No strong auto-reply patterns detected"

        # --- Repetition check (exact duplicate → confirmed) ---
        with self._lock:
            history = self._history[conversation_id]

            # Count consecutive auto-replies from the end of history
            consecutive = 0
            for _, was_auto in reversed(history):
                if was_auto:
                    consecutive += 1
                else:
                    break

            # Check if this exact message was sent before in this conversation
            all_messages = [m for m, _ in history]
            if text in all_messages:
                confidence = max(confidence, 0.98)
                reason = f"Exact duplicate of a previous message in this conversation"
                consecutive += 1

            is_auto = confidence >= 0.70
            history.append((text, is_auto))
            # Include current message in consecutive count
            final_consecutive = consecutive + (1 if is_auto else 0)

        return {
            "is_auto_reply": is_auto,
            "confidence": round(confidence, 2),
            "reason": reason,
            "consecutive_auto_count": final_consecutive,
        }

    def get_consecutive_count(self, conversation_id: str) -> int:
        """How many consecutive auto-replies at the end of this conversation."""
        with self._lock:
            history = self._history.get(conversation_id, [])
            count = 0
            for _, was_auto in reversed(history):
                if was_auto:
                    count += 1
                else:
                    break
            return count

    def reset_conversation(self, conversation_id: str) -> None:
        with self._lock:
            self._history.pop(conversation_id, None)

    def clear(self) -> None:
        with self._lock:
            self._history.clear()


# ---------------------------------------------------------------------------
# Intent transition detection
# ---------------------------------------------------------------------------

_COMMIT_PATTERNS = [
    r"\b(yes|yeah|yep|yup|ha(an?n?)?|haa)\b",
    r"\b(ok|okay|ok(ay)? (let'?s|go)|ok (do it|proceed))\b",
    r"\b(let'?s (do it|go ahead|proceed|start))\b",
    r"\bgo ahead\b",
    r"\bproceed\b",
    r"\bconfirm\b",
    r"\b(sounds good|great idea|perfect)\b",
    r"\b(what'?s next|next step|start it|do it)\b",
    r"\b(chalte hain|karo|kar do|haan karo|bilkul|zaroor)\b",
]
_COMMIT_COMPILED = [re.compile(p, re.IGNORECASE | re.UNICODE) for p in _COMMIT_PATTERNS]

_DECLINE_PATTERNS = [
    r"\b(no|nahi|nope|not interested|mat karo|band karo|stop)\b",
    r"\b(not now|abhi nahi|later|baad mein)\b",
    r"\b(don'?t (want|need)|don'?t bother)\b",
]
_DECLINE_COMPILED = [re.compile(p, re.IGNORECASE | re.UNICODE) for p in _DECLINE_PATTERNS]

_HOSTILE_PATTERNS = [
    r"\b(stop (messaging|sending|contacting)|spam|useless|waste|annoying|irritating)\b",
    r"\b(don'?t (message|contact|bother) (me|us))\b",
    r"\b(block|report|unsubscribe|opt.?out)\b",
    r"\b(bandh karo|pareshan mat karo|bhejo mat)\b",
]
_HOSTILE_COMPILED = [re.compile(p, re.IGNORECASE | re.UNICODE) for p in _HOSTILE_PATTERNS]


def classify_intent(message: str) -> str:
    """
    Classify merchant message intent.

    Returns:
        "commit"    — merchant said yes/let's do it → switch to action mode
        "decline"   — merchant said not now/no
        "hostile"   — merchant expressed frustration / opt-out
        "question"  — merchant asked a question
        "unknown"   — no clear signal
    """
    text = message.strip()

    hostile_hits = sum(1 for p in _HOSTILE_COMPILED if p.search(text))
    if hostile_hits >= 1:
        return "hostile"

    commit_hits = sum(1 for p in _COMMIT_COMPILED if p.search(text))
    decline_hits = sum(1 for p in _DECLINE_COMPILED if p.search(text))

    if commit_hits > decline_hits and commit_hits >= 1:
        return "commit"
    if decline_hits >= 1 and decline_hits >= commit_hits:
        return "decline"

    if "?" in text:
        return "question"

    return "unknown"
