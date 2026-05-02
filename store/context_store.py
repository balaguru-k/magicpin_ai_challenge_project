"""
Thread-safe, versioned, in-memory context store.

Stores all 4 context types:  category | merchant | customer | trigger
Key = (scope, context_id)
Value = { "version": int, "payload": dict }

Rules (per challenge spec):
  - Idempotent on (context_id, version) — re-posting same version is a no-op → return stale_version
  - Higher version replaces prior version atomically
  - Bot must persist context until teardown
"""

from __future__ import annotations

import threading
from datetime import datetime, timezone
from typing import Dict, Optional, Tuple


VALID_SCOPES = frozenset({"category", "merchant", "customer", "trigger"})

ContextKey = Tuple[str, str]   # (scope, context_id)


class ContextStore:
    """
    Central in-memory store for all 4 context dimensions.
    All methods are thread-safe.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        # (scope, context_id) → {"version": int, "payload": dict, "stored_at": str}
        self._data: Dict[ContextKey, dict] = {}
        # Track counts per scope for /healthz
        self._counts: Dict[str, int] = {s: 0 for s in VALID_SCOPES}

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    def put(
        self,
        scope: str,
        context_id: str,
        version: int,
        payload: dict,
    ) -> dict:
        """
        Store or update a context entry.

        Returns:
            {"accepted": True, "ack_id": ..., "stored_at": ...}
            {"accepted": False, "reason": "stale_version", "current_version": int}
            {"accepted": False, "reason": "invalid_scope", "details": str}
        """
        if scope not in VALID_SCOPES:
            return {
                "accepted": False,
                "reason": "invalid_scope",
                "details": f"scope must be one of {sorted(VALID_SCOPES)}, got '{scope}'",
            }

        key: ContextKey = (scope, context_id)
        stored_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")

        with self._lock:
            existing = self._data.get(key)
            if existing is not None and existing["version"] >= version:
                return {
                    "accepted": False,
                    "reason": "stale_version",
                    "current_version": existing["version"],
                }

            is_new = existing is None
            self._data[key] = {
                "version": version,
                "payload": payload,
                "stored_at": stored_at,
            }
            if is_new:
                self._counts[scope] = self._counts.get(scope, 0) + 1

        ack_id = f"ack_{context_id}_v{version}"
        return {"accepted": True, "ack_id": ack_id, "stored_at": stored_at}

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    def get_payload(self, scope: str, context_id: str) -> Optional[dict]:
        """Return the payload dict for the given (scope, context_id), or None."""
        with self._lock:
            entry = self._data.get((scope, context_id))
            return entry["payload"] if entry else None

    def get_entry(self, scope: str, context_id: str) -> Optional[dict]:
        """Return the full entry (version + payload + stored_at), or None."""
        with self._lock:
            return self._data.get((scope, context_id))

    def get_all_by_scope(self, scope: str) -> Dict[str, dict]:
        """Return {context_id: payload} for every entry of the given scope."""
        with self._lock:
            return {
                cid: entry["payload"]
                for (sc, cid), entry in self._data.items()
                if sc == scope
            }

    # ------------------------------------------------------------------
    # Category helpers
    # ------------------------------------------------------------------

    def get_category(self, slug: str) -> Optional[dict]:
        return self.get_payload("category", slug)

    def get_merchant(self, merchant_id: str) -> Optional[dict]:
        return self.get_payload("merchant", merchant_id)

    def get_customer(self, customer_id: str) -> Optional[dict]:
        return self.get_payload("customer", customer_id)

    def get_trigger(self, trigger_id: str) -> Optional[dict]:
        return self.get_payload("trigger", trigger_id)

    def get_category_for_merchant(self, merchant: dict) -> Optional[dict]:
        """Convenience: look up the category context for a merchant payload."""
        slug = merchant.get("category_slug") or merchant.get("slug")
        if not slug:
            return None
        return self.get_category(slug)

    # ------------------------------------------------------------------
    # Health / admin
    # ------------------------------------------------------------------

    def counts(self) -> Dict[str, int]:
        with self._lock:
            return dict(self._counts)

    def teardown(self) -> None:
        """Wipe all state (called on POST /v1/teardown)."""
        with self._lock:
            self._data.clear()
            for k in self._counts:
                self._counts[k] = 0

    def __len__(self) -> int:
        with self._lock:
            return len(self._data)
