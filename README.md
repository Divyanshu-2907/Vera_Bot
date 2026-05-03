# Vera Bot — Magicpin AI Challenge Submission

**Author:** Divyanshu Kumar  
**Model:** `gemini-1.5-flash`  
**Approach:** Context-grounded deterministic composer

---

## Architecture

```
POST /v1/context  →  In-memory ContextStore (scope → id → versioned payload)
POST /v1/tick     →  Trigger × Merchant × Category fusion → Gemini 1.5 Flash → actions[]
POST /v1/reply    →  History-aware Gemini call → send | wait | end
GET  /v1/healthz  →  Uptime + context counts
GET  /v1/metadata →  Team info
```

### Design Decisions

1. **Grounding first** — Every compose call injects the full merchant payload, trigger payload, and category guide as structured JSON into Gemini's prompt. Gemini cannot invent facts it wasn't given.

2. **Deterministic suppression** — Each tick action includes a `suppression_key` scoped to `category:trigger:week` to prevent duplicate sends.

3. **Versioned context** — `/v1/context` is idempotent: same version = no-op, higher version = atomic replace.

4. **Fallback resilience** — If Gemini call fails, a safe generic message is returned so the bot stays live (3-failure disqualification avoided).

5. **Reply state machine** — History is stored per `conversation_id`. The reply prompt gives Gemini the last 6 turns + merchant context to decide `send | wait | end`.

---

## Deploy to Railway (fastest, free tier works)

1. Push this folder to GitHub
2. Go to [railway.app](https://railway.app) → New Project → Deploy from GitHub
3. Set environment variable: `GEMINI_API_KEY=AIzaSy...`
4. Railway auto-detects `Procfile` and deploys

Your public URL will be: `https://vera-bot-production.up.railway.app`

## Deploy to Render

1. Push to GitHub
2. Go to [render.com](https://render.com) → New Web Service → connect repo
3. Set env var: `GEMINI_API_KEY=AIzaSy...`
4. Render uses `render.yaml` automatically

## Local Development

```bash
pip install -r requirements.txt
export GEMINI_API_KEY=AIzaSy...
uvicorn main:app --reload --port 8000

# In another terminal:
python test_local.py
```

## Quick curl test

```bash
curl http://localhost:8000/v1/healthz
curl http://localhost:8000/v1/metadata
```

---

## Scoring Strategy

| Dimension | Approach |
|---|---|
| Decision quality | Gemini selects the sharpest trigger signal; prompt enforces "choose one signal" |
| Specificity | Merchant offers, CTR, peer benchmarks injected verbatim into prompt |
| Category fit | Category JSON includes tone, avoid-list, and offer patterns |
| Merchant fit | Full identity + performance + offer catalog in every compose call |
| Engagement | Prompt enforces single CTA, low-friction yes/no framing |
