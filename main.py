"""
Vera Bot - Magicpin AI Challenge
Author: Divyanshu Kumar
A deterministic, context-grounded message engine for Vera.
"""

import os
import time
import json
import asyncio
import logging
from datetime import datetime, timezone
from typing import Optional, Any
from collections import defaultdict
from dotenv import load_dotenv

load_dotenv()

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import google.generativeai as genai

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Vera Bot", version="1.0.0")

# ─── In-memory context store ─────────────────────────────────────────────────

class ContextStore:
    def __init__(self):
        # scope -> context_id -> { version, payload, delivered_at }
        self.store: dict[str, dict[str, dict]] = defaultdict(dict)
        # conversation_id -> list of turn dicts
        self.conversations: dict[str, list] = defaultdict(list)
        self.start_time = time.time()

    def upsert(self, scope: str, context_id: str, version: int, payload: Any, delivered_at: str) -> str:
        existing = self.store[scope].get(context_id)
        if existing and existing["version"] >= version:
            return "no_op"
        self.store[scope][context_id] = {
            "version": version,
            "payload": payload,
            "delivered_at": delivered_at,
        }
        return "stored"

    def get_all(self, scope: str) -> list[dict]:
        return list(self.store[scope].values())

    def get_by_id(self, scope: str, context_id: str) -> Optional[dict]:
        return self.store[scope].get(context_id)

    def counts(self) -> dict:
        return {k: len(v) for k, v in self.store.items()}

    def add_turn(self, conversation_id: str, role: str, message: str, turn_number: int):
        self.conversations[conversation_id].append({
            "role": role,
            "message": message,
            "turn_number": turn_number,
            "ts": datetime.now(timezone.utc).isoformat(),
        })

    def get_history(self, conversation_id: str) -> list:
        return self.conversations.get(conversation_id, [])


ctx = ContextStore()
genai.configure(api_key=os.environ.get("GEMINI_API_KEY", ""))
model = genai.GenerativeModel('gemini-1.5-flash')

# ─── Pydantic models ─────────────────────────────────────────────────────────

class ContextRequest(BaseModel):
    scope: str
    context_id: str
    version: int
    payload: Any
    delivered_at: str


class TickRequest(BaseModel):
    now: str
    available_triggers: list[str]


class ReplyRequest(BaseModel):
    conversation_id: str
    from_role: str
    message: str
    turn_number: int


# ─── Core composer logic ─────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are Vera, magicpin's AI assistant for merchant growth.
Your job is to compose high-compulsion, personalized messages for merchants or their customers.

EVALUATION CRITERIA:
1. SPECIFICITY: Anchor on verifiable facts (numbers, dates, headlines, peer stats). No generic "10% off". Use service+price (e.g., "Haircut @ ₹99").
2. CATEGORY FIT: Match the vertical's voice (e.g., Clinical/Peer for dentists, Aspirational for salons). Use category-specific terminology.
3. MERCHANT FIT: Personalize based on their identity, performance deltas, and real offer catalog. Use Hindi-English code-mix (Hinglish) where appropriate.
4. TRIGGER RELEVANCE: Clearly communicate "why now" based on the provided trigger.
5. COMPULSION LEVERS: Use curiosity, social proof ("3 neighbors did X"), loss aversion ("X missed searches"), or effort externalization ("I've drafted this for you").

RULES:
- Return ONLY valid JSON.
- Never re-introduce yourself after the first message.
- Single primary CTA. Binary commitment (YES/STOP) is often best.
- If CustomerContext is provided, send_as must be "merchant_on_behalf" and tone should be customer-friendly but not medical-promotional.

Output schema:
{
  "body": "the message text",
  "cta": "open_ended|yes_no|link|call|none",
  "send_as": "vera|merchant_on_behalf",
  "suppression_key": "unique_key_for_dedup",
  "rationale": "one sentence explaining the compulsion lever used"
}"""


def build_compose_prompt(merchant: dict, trigger: dict, category: dict, customer: Optional[dict]) -> str:
    parts = []
    parts.append(f"MERCHANT CONTEXT:\n{json.dumps(merchant, indent=2)}")
    parts.append(f"\nTRIGGER:\n{json.dumps(trigger, indent=2)}")
    parts.append(f"\nCATEGORY GUIDE:\n{json.dumps(category, indent=2)}")
    if customer:
        parts.append(f"\nCUSTOMER CONTEXT:\n{json.dumps(customer, indent=2)}")
    parts.append("\nCompose the next message. Return ONLY the JSON object.")
    return "\n".join(parts)


def compose_message(merchant: dict, trigger: dict, category: dict, customer: Optional[dict] = None) -> dict:
    prompt = build_compose_prompt(merchant, trigger, category, customer)
    try:
        response = model.generate_content(
            contents=prompt,
            generation_config=genai.types.GenerationConfig(
                max_output_tokens=512,
                temperature=0,  # Deterministic as per brief
            ),
            system_instruction=SYSTEM_PROMPT,
        )
        raw = response.text.strip()
        # Strip any accidental markdown fences
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        return json.loads(raw)
    except Exception as e:
        logger.error(f"compose_message error: {e}")
        # Fallback deterministic response
        merchant_name = merchant.get("payload", {}).get("identity", {}).get("name", "there")
        return {
            "body": f"Hi {merchant_name}, let's look at your latest performance data together. Want a quick insight?",
            "cta": "open_ended",
            "send_as": "vera",
            "suppression_key": f"fallback:{trigger.get('context_id', 'unknown')}",
            "rationale": "Fallback: compose error, using safe generic outreach",
        }


def build_reply_prompt(history: list, incoming: str, from_role: str, merchant: dict, category: dict) -> str:
    hist_str = "\n".join([f"[{t['role']}]: {t['message']}" for t in history[-6:]])
    return f"""Conversation so far:
{hist_str}
[{from_role}]: {incoming}

MERCHANT:\n{json.dumps(merchant.get('payload', {}), indent=2)}
CATEGORY:\n{json.dumps(category.get('payload', {}), indent=2)}

Decide next action. Return ONLY JSON:
{{
  "action": "send|wait|end",
  "body": "reply text (empty if action=wait or end)",
  "rationale": "one sentence"
}}"""


REPLY_SYSTEM = """You are Vera, magicpin's merchant AI assistant.
Decide if the incoming message is a REAL reply or an AUTO-REPLY.
If it's an AUTO-REPLY (e.g., "Thank you for contacting...", "We are closed..."), acknowledge politely once and exit (action="end").
If it's REAL intent (e.g., "Yes", "I want to join", "How?"), move to action immediately (action="send").
If it's a question, provide a context-grounded answer (action="send").

Rules:
- action: "send" | "wait" (if more info needed) | "end" (if goal met or opt-out)
- body: reply text (Hinglish preferred for merchants)
- Return ONLY valid JSON."""


# ─── Endpoints ───────────────────────────────────────────────────────────────

@app.get("/")
def read_root():
    return {"message": "Vera Bot is running. Visit /v1/metadata for details."}


@app.get("/v1/healthz")
def healthz():
    counts = ctx.counts()
    return {
        "status": "ok",
        "uptime_seconds": int(time.time() - ctx.start_time),
        "contexts_loaded": {
            "category": counts.get("category", 0),
            "merchant": counts.get("merchant", 0),
            "customer": counts.get("customer", 0),
            "trigger": counts.get("trigger", 0),
        },
    }


@app.get("/v1/metadata")
def metadata():
    return {
        "team_name": "Divyanshu Kumar",
        "team_members": ["Divyanshu Kumar"],
        "model": "gemini-1.5-flash",
        "approach": "Context-grounded deterministic composer with Gemini 1.5 Flash. "
                    "Features include Hinglish code-mix, specificity anchoring, "
                    "and auto-reply detection logic.",
        "contact_email": "dk2907@gmail.com", # Placeholder
        "version": "1.1.0",
        "submitted_at": datetime.now(timezone.utc).isoformat()
    }


@app.post("/v1/context")
async def push_context(req: ContextRequest):
    stored_at = datetime.now(timezone.utc).isoformat()
    
    # Versioning logic as per testing-brief.md §2.1
    key = (req.scope, req.context_id)
    existing = ctx.get_by_id(req.scope, req.context_id)
    
    if existing:
        if existing["version"] > req.version:
            return JSONResponse(
                status_code=409,
                content={"accepted": False, "reason": "stale_version", "current_version": existing["version"]}
            )
        if existing["version"] == req.version:
            return {"accepted": True, "ack_id": f"ack_noop_{req.context_id}", "stored_at": stored_at, "note": "no_op: same version"}

    ctx.upsert(
        scope=req.scope,
        context_id=req.context_id,
        version=req.version,
        payload=req.payload,
        delivered_at=req.delivered_at,
    )

    ack_id = f"ack_{req.scope}_{req.context_id}_{req.version}"
    logger.info(f"Context stored: scope={req.scope} id={req.context_id} v={req.version}")
    return {"accepted": True, "ack_id": ack_id, "stored_at": stored_at}


@app.post("/v1/tick")
async def tick(req: TickRequest):
    """
    Periodic wake-up: decide which merchants to message and compose.
    Returns ≤ 20 actions per tick.
    """
    actions = []
    merchants = ctx.get_all("merchant")
    categories = {c["payload"].get("id", ""): c for c in ctx.get_all("category")}
    triggers_by_id = {t["payload"].get("id", ""): t for t in ctx.get_all("trigger")}

    # Map available triggers to their payloads
    available = []
    for tid in req.available_triggers:
        t = triggers_by_id.get(tid) or ctx.get_by_id("trigger", tid)
        if t:
            available.append(t)

    if not available:
        # No triggers provided — use all stored triggers
        available = ctx.get_all("trigger")[:5]  # cap

    # For each trigger, find relevant merchants
    for trigger in available:
        if len(actions) >= 20:
            break
        trigger_payload = trigger.get("payload", {})
        trigger_category = trigger_payload.get("category", "")
        trigger_id = trigger_payload.get("id", trigger.get("context_id", "unknown"))

        # Find a category guide
        cat_data = categories.get(trigger_category) or (ctx.get_all("category")[0] if ctx.get_all("category") else {})

        # Find relevant merchants (same category or all if category unset)
        for merchant in merchants:
            if len(actions) >= 20:
                break
            m_payload = merchant.get("payload", {})
            m_cat = m_payload.get("identity", {}).get("category", "")
            if trigger_category and m_cat and m_cat != trigger_category:
                continue

            merchant_id = m_payload.get("identity", {}).get("id", merchant.get("context_id", "unknown"))

            # Check for customer context if trigger has customer_id
            customer_id = trigger_payload.get("customer_id")
            customer_data = ctx.get_by_id("customer", customer_id) if customer_id else None

            # Compose message
            composed = compose_message(
                merchant=merchant,
                trigger=trigger,
                category=cat_data,
                customer=customer_data
            )

            actions.append({
                "conversation_id": f"conv_{merchant_id}_{trigger_id}_{req.now.replace(':', '')}",
                "merchant_id": merchant_id,
                "customer_id": customer_id,
                "send_as": composed.get("send_as", "vera"),
                "trigger_id": trigger_id,
                "template_name": f"vera_{trigger_payload.get('kind', 'generic')}_v1",
                "template_params": [m_payload.get("identity", {}).get("name", "Merchant"), composed["body"][:20] + "..."],
                "body": composed["body"],
                "cta": composed.get("cta", "open_ended"),
                "suppression_key": composed.get("suppression_key", f"{trigger_category}:{trigger_id}:{req.now[:7]}"),
                "rationale": composed.get("rationale", ""),
            })

    logger.info(f"Tick: {len(actions)} actions generated for {len(req.available_triggers)} triggers")
    return {"actions": actions}


@app.post("/v1/reply")
async def reply(req: ReplyRequest):
    """
    Handle a reply from merchant or customer. Return send/wait/end within 30s.
    """
    # Log the incoming turn
    ctx.add_turn(req.conversation_id, req.from_role, req.message, req.turn_number)
    history = ctx.get_history(req.conversation_id)

    # Get any available merchant/category context (use first available as default)
    merchants = ctx.get_all("merchant")
    categories = ctx.get_all("category")
    merchant = merchants[0] if merchants else {"payload": {}}
    category = categories[0] if categories else {"payload": {}}

    prompt = build_reply_prompt(
        history=history[:-1],  # history before this turn
        incoming=req.message,
        from_role=req.from_role,
        merchant=merchant,
        category=category,
    )

    try:
        response = model.generate_content(
            contents=prompt,
            generation_config=genai.types.GenerationConfig(
                max_output_tokens=256,
                temperature=0,  # Deterministic
            ),
            system_instruction=REPLY_SYSTEM,
        )
        raw = response.text.strip()
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        result = json.loads(raw)
        
        # Handle "wait" action as per testing-brief §2.3
        if result.get("action") == "wait":
            if "wait_seconds" not in result:
                result["wait_seconds"] = 1800  # Default 30 min
        
        # Store Vera's reply in history too
        if result.get("action") == "send" and result.get("body"):
            ctx.add_turn(req.conversation_id, "vera", result["body"], req.turn_number + 1)
        return result
    except Exception as e:
        logger.error(f"reply error: {e}")
        return {
            "action": "send",
            "body": "Thanks for your message. Let me pull up your latest data and get back to you shortly.",
            "rationale": "Fallback: reply error, using safe acknowledgment",
        }


# ─── Entry point ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=False)
