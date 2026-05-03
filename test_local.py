#!/usr/bin/env python3
"""
Local smoke-test for the Vera bot endpoints.
Run: python test_local.py
Bot must be running on http://localhost:8000
"""

import json
import urllib.request
import urllib.error

BASE = "http://localhost:8000"

def post(path, data):
    body = json.dumps(data).encode()
    req = urllib.request.Request(
        BASE + path, data=body,
        headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read())

def get(path):
    with urllib.request.urlopen(BASE + path, timeout=10) as r:
        return json.loads(r.read())

def check(label, result):
    print(f"✅  {label}")
    print(json.dumps(result, indent=2))
    print()

# ── healthz ──────────────────────────────────────────────────────────────────
r = get("/v1/healthz")
assert r["status"] == "ok", "healthz failed"
check("GET /v1/healthz", r)

# ── metadata ─────────────────────────────────────────────────────────────────
r = get("/v1/metadata")
assert "team_name" in r
check("GET /v1/metadata", r)

# ── push category context ─────────────────────────────────────────────────────
r = post("/v1/context", {
    "scope": "category",
    "context_id": "cat_dentists",
    "version": 1,
    "payload": {
        "id": "dentists",
        "tone": "clinical-trust",
        "offer_patterns": ["discounted checkup", "free consultation", "combo package"],
        "seasonal_moments": ["Children's Dental Health Month", "New Year resolutions"],
        "avoid": ["aggressive sales language", "fear-mongering"]
    },
    "delivered_at": "2026-04-29T10:00:00Z"
})
check("POST /v1/context (category)", r)

# ── push merchant context ─────────────────────────────────────────────────────
r = post("/v1/context", {
    "scope": "merchant",
    "context_id": "m_001_drmeera",
    "version": 1,
    "payload": {
        "identity": {
            "id": "m_001_drmeera",
            "name": "Dr. Meera's Dental Clinic",
            "category": "dentists",
            "location": "South Delhi",
            "owner": "Dr. Meera Sharma"
        },
        "performance": {
            "ctr": 2.1,
            "peer_median_ctr": 3.0,
            "monthly_footfall": 120,
            "rating": 4.3
        },
        "offers": [
            {"name": "Dental Cleaning", "price": 299, "currency": "INR"},
            {"name": "Full Checkup", "price": 499, "currency": "INR"}
        ]
    },
    "delivered_at": "2026-04-29T10:00:00Z"
})
check("POST /v1/context (merchant)", r)

# ── push trigger context ──────────────────────────────────────────────────────
r = post("/v1/context", {
    "scope": "trigger",
    "context_id": "trg_research_digest_dentists",
    "version": 1,
    "payload": {
        "id": "trg_research_digest_dentists",
        "category": "dentists",
        "type": "research_digest",
        "headline": "190 people in South Delhi searched for 'Dental Check Up' this week",
        "urgency": "high",
        "fired_at": "2026-04-29T10:15:00Z"
    },
    "delivered_at": "2026-04-29T10:15:00Z"
})
check("POST /v1/context (trigger)", r)

# ── tick ──────────────────────────────────────────────────────────────────────
print("Calling /v1/tick (this calls Claude, may take a few seconds)...")
r = post("/v1/tick", {
    "now": "2026-04-29T10:30:00Z",
    "available_triggers": ["trg_research_digest_dentists"]
})
assert "actions" in r
check("POST /v1/tick", r)

# ── reply ─────────────────────────────────────────────────────────────────────
if r["actions"]:
    print("Simulating merchant reply 'Yes, send me more details'...")
    rep = post("/v1/reply", {
        "conversation_id": "conv_001",
        "from_role": "merchant",
        "message": "Yes, send me more details about the campaign",
        "turn_number": 2
    })
    assert rep["action"] in ("send", "wait", "end")
    check("POST /v1/reply", rep)

print("✅  All checks passed. Bot is ready for submission.")
