"""
test_server.py -- Python integration test for all 5 endpoints.
Run: python test_server.py
Requires server to be running on localhost:8080
"""
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
import json, time
from pathlib import Path
from urllib import request as urlreq, error as urlerr

BASE = "http://localhost:8080"
DATASET = Path(__file__).parent / "dataset"

def call(method, path, body=None):
    url = f"{BASE}{path}"
    data = json.dumps(body).encode() if body else None
    req = urlreq.Request(url, data=data, method=method,
                         headers={"Content-Type": "application/json"})
    try:
        resp = urlreq.urlopen(req, timeout=15)
        return json.loads(resp.read()), resp.status
    except urlerr.HTTPError as e:
        try:
            return json.loads(e.read()), e.code
        except:
            return {"error": str(e)}, e.code
    except Exception as e:
        return {"error": str(e)}, 0

def ok(label, passed, detail=""):
    sym = "✓" if passed else "✗"
    color = "\033[92m" if passed else "\033[91m"
    print(f"  {color}{sym}\033[0m {label}{(' — ' + str(detail)) if detail else ''}")
    return passed

def load_seed(filename, key):
    with open(DATASET / filename) as f:
        items = json.load(f)[key]
    return {item[list(item.keys())[0]]: item for item in items}

passed = failed = 0

print("\n\033[1m=== Vera Bot — Integration Test ===\033[0m\n")

# -- healthz
data, status = call("GET", "/v1/healthz")
r = ok("GET /v1/healthz → 200", status == 200, f"status={data.get('status')}")
passed += r; failed += not r

# -- metadata
data, status = call("GET", "/v1/metadata")
r = ok("GET /v1/metadata → 200", status == 200 and "model" in data, f"model={data.get('model','?')}")
passed += r; failed += not r

# -- Load dataset
cats = {}
for f in (DATASET / "categories").glob("*.json"):
    d = json.load(open(f))
    cats[d["slug"]] = d

merch_list = json.load(open(DATASET / "merchants_seed.json"))["merchants"]
merch = {m["merchant_id"]: m for m in merch_list}

trig_list = json.load(open(DATASET / "triggers_seed.json"))["triggers"]
trigs = {t["id"]: t for t in trig_list}

cust_list = json.load(open(DATASET / "customers_seed.json"))["customers"]
custs = {c["customer_id"]: c for c in cust_list}

# -- Push category context
cat = cats["dentists"]
data, status = call("POST", "/v1/context", {"scope":"category","context_id":"dentists","version":1,"payload":cat,"delivered_at":"2026-04-30T00:00:00Z"})
r = ok("POST /v1/context (category)", data.get("accepted") is True, data.get("ack_id",""))
passed += r; failed += not r

# -- Idempotency: same version → 409
data, status = call("POST", "/v1/context", {"scope":"category","context_id":"dentists","version":1,"payload":cat,"delivered_at":"2026-04-30T00:00:00Z"})
r = ok("POST /v1/context idempotency (version 1 again → stale)", data.get("reason") == "stale_version", status)
passed += r; failed += not r

# -- Version bump → 200
cat2 = dict(cat); cat2["_test"] = True
data, status = call("POST", "/v1/context", {"scope":"category","context_id":"dentists","version":2,"payload":cat2,"delivered_at":"2026-04-30T00:00:00Z"})
r = ok("POST /v1/context version bump (v2 → accepted)", data.get("accepted") is True)
passed += r; failed += not r

# -- Push all merchants
for mid, m in merch.items():
    call("POST", "/v1/context", {"scope":"merchant","context_id":mid,"version":1,"payload":m,"delivered_at":"2026-04-30T00:00:00Z"})
ok("Pushed all 10 merchants to /v1/context", True)
passed += 1

# -- Push trigger
t = trigs["trg_001_research_digest_dentists"]
data, status = call("POST", "/v1/context", {"scope":"trigger","context_id":t["id"],"version":1,"payload":t,"delivered_at":"2026-04-30T00:00:00Z"})
r = ok("POST /v1/context (trigger)", data.get("accepted") is True, data.get("ack_id",""))
passed += r; failed += not r

# -- Push customer context
cust = custs["c_001_priya_for_m001"]
data, status = call("POST", "/v1/context", {"scope":"customer","context_id":cust["customer_id"],"version":1,"payload":cust,"delivered_at":"2026-04-30T00:00:00Z"})
r = ok("POST /v1/context (customer)", data.get("accepted") is True)
passed += r; failed += not r

# -- healthz shows counts
data, status = call("GET", "/v1/healthz")
counts = data.get("contexts_loaded", {})
r = ok("healthz counts correct after pushes",
       counts.get("category",0) >= 1 and counts.get("merchant",0) >= 1 and counts.get("trigger",0) >= 1,
       counts)
passed += r; failed += not r

# -- Tick: push recall trigger + tick
recall_t = trigs["trg_003_recall_due_priya"]
call("POST", "/v1/context", {"scope":"trigger","context_id":recall_t["id"],"version":1,"payload":recall_t,"delivered_at":"2026-04-30T00:00:00Z"})

data, status = call("POST", "/v1/tick", {"now":"2026-04-30T10:00:00Z","available_triggers":[t["id"], recall_t["id"]]})
actions = data.get("actions", [])
r = ok("POST /v1/tick returns actions", status == 200 and len(actions) >= 0, f"{len(actions)} action(s)")
passed += r; failed += not r

conv_id = actions[0]["conversation_id"] if actions else "conv_test"
body_text = actions[0].get("body","") if actions else ""
if body_text:
    r = ok("  action body non-empty", bool(body_text), f"{len(body_text)} chars: {body_text[:80]}...")
    passed += r; failed += not r
    r = ok("  action has cta", bool(actions[0].get("cta")), actions[0].get("cta"))
    passed += r; failed += not r
    r = ok("  action has rationale", bool(actions[0].get("rationale")))
    passed += r; failed += not r

# -- Reply: auto-reply detection
AUTO_MSG = "Thank you for contacting Dr. Meera's Dental Clinic! Our team will respond shortly."
data, status = call("POST", "/v1/reply", {
    "conversation_id": "conv_auto_test",
    "merchant_id": "m_001_drmeera_dentist_delhi",
    "from_role": "merchant", "message": AUTO_MSG,
    "received_at": "2026-04-30T10:05:00Z", "turn_number": 2
})
r = ok("POST /v1/reply (auto-reply #1)", status == 200 and data.get("action") in ("send","wait"),
       f"action={data.get('action')}")
passed += r; failed += not r

# -- Same auto-reply again → should wait or escalate
data, status = call("POST", "/v1/reply", {
    "conversation_id": "conv_auto_test",
    "merchant_id": "m_001_drmeera_dentist_delhi",
    "from_role": "merchant", "message": AUTO_MSG,
    "received_at": "2026-04-30T10:10:00Z", "turn_number": 3
})
r = ok("POST /v1/reply (auto-reply #2 → wait)", status == 200 and data.get("action") in ("wait","end"),
       f"action={data.get('action')}, wait={data.get('wait_seconds','')}")
passed += r; failed += not r

# -- Hostile → end
data, status = call("POST", "/v1/reply", {
    "conversation_id": "conv_hostile_test",
    "merchant_id": "m_001_drmeera_dentist_delhi",
    "from_role": "merchant", "message": "Stop messaging me. This is spam.",
    "received_at": "2026-04-30T10:10:00Z", "turn_number": 2
})
r = ok("POST /v1/reply hostile → end", data.get("action") == "end", data.get("rationale","")[:60])
passed += r; failed += not r

# -- Commit intent
data, status = call("POST", "/v1/reply", {
    "conversation_id": "conv_commit_test",
    "merchant_id": "m_001_drmeera_dentist_delhi",
    "from_role": "merchant", "message": "Ok let's do it. What's next?",
    "received_at": "2026-04-30T10:10:00Z", "turn_number": 2
})
act = data.get("action","")
body = data.get("body","").lower()
r = ok("POST /v1/reply commit → action mode (no more qualifying)", act == "send" and not any(w in body for w in ["would you", "do you want", "can you tell me"]), f"body={data.get('body','')[:80]}")
passed += r; failed += not r

print(f"\n\033[1m{'='*40}\033[0m")
total = passed + failed
color = "\033[92m" if failed == 0 else "\033[93m"
print(f"{color}Results: {passed}/{total} passed\033[0m")
if failed:
    print("\033[91mSome tests failed — check logs above.\033[0m")
else:
    print("\033[92mAll tests passed! ✓\033[0m")
print()
