# WhatsApp AI Receptionist

A bilingual (English / Arabic) **AI receptionist for WhatsApp**, built for a fictional Dubai dental clinic. It answers questions from the clinic's knowledge base (RAG), checks real availability and **books appointments**, captures **sales leads** to Google Sheets, and **hands conversations to a human** when it should. Staff get an inbox that shows each conversation together with what the bot did and why it handed a chat over.

![CI](https://github.com/hamzaN1/whatsapp-ai-receptionist/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

<p align="center">
  <img src="docs/inbox.png" width="860" alt="Staff inbox: chats waiting for staff, the conversation with the bot's actions inline, and the customer's appointments">
  <br><sub>Staff inbox. Chats the bot handed over sit at the top with the reason; the bot's actions show inline in plain words (demo conversation)</sub>
</p>

| Handoff in Arabic | Appointment book |
|---|---|
| <img src="docs/handoff.png" alt="A chat the bot handed to staff, with the reason shown"> | <img src="docs/appointments.png" alt="Appointments grouped by day"> |

## What it does

| | |
|---|---|
| 💬 **Answers questions** | Prices, insurance, parking, policies, FAQs, retrieved from Markdown files with RAG. If the answer isn't there, it says so instead of guessing. |
| 📅 **Books appointments** | Checks real availability (opening hours, which doctor does which service on which day, existing bookings, minimum notice). It always confirms before booking and returns a reference like `AN-7X52GK`. |
| ❌ **Cancels / lists bookings** | Customers can only touch their own appointments. The phone number comes from WhatsApp, never from the model. |
| 🎯 **Captures leads** | People interested in high-value treatments (aligners, implants, veneers) are saved and synced to Google Sheets for the sales team. |
| 🙋 **Hands off to humans** | For complaints, policy-specific insurance questions, explicit requests for a person, or when the agent is stuck. The bot then goes quiet and staff reply from the dashboard. |
| 🚨 **Emergency guardrail** | Messages about bleeding, a knocked-out tooth, etc. skip the LLM entirely and get a fixed safety reply plus an immediate handoff. |
| 🌍 **English + Arabic** | The agent replies in the customer's language, and the dashboard renders right-to-left text correctly. |

## Architecture

```mermaid
flowchart LR
    WA[WhatsApp user] -->|message| Meta[WhatsApp Cloud API]
    Meta -->|webhook + HMAC signature| API[FastAPI /webhook]
    API -->|200 immediately| Meta
    API -.background task.-> SVC[ConversationService]

    subgraph Core
      SVC -->|dedupe, per-phone lock| G{Guardrails}
      G -->|emergency| H[Fixed reply + handoff]
      G -->|normal| AG[Agent loop]
      AG <-->|tool calls| LLM[OpenAI]
      AG --> T[Tools]
      T --> RAG[(Knowledge base<br/>numpy vectors)]
      T --> SCH[Scheduler]
      T --> DB[(SQLite / Postgres)]
      T --> GS[Google Sheets]
    end

    SVC -->|reply| Meta
    Staff[Clinic staff] --> DASH[Admin dashboard] --> SVC
```

**The flow for one message:**

1. **Webhook** verifies Meta's `X-Hub-Signature-256`, parses the payload, returns `200` right away (slow responses trigger Meta retries), and processes the message in the background.
2. **ConversationService** drops duplicates by WhatsApp message id, stores the message, and serialises messages per phone number so quick bursts are answered in order.
3. If a **human owns the chat**, the bot stays silent. If the **emergency guardrail** matches, it sends a fixed safety message and hands off.
4. Otherwise the **agent loop** runs: system prompt (with today's date, services, doctors) + last 20 messages → model → tool calls → results back to the model → … → final reply. The loop is capped at 6 steps; when it runs out it hands off instead of looping forever.
5. The reply and every tool call are stored, so staff can see *why* the bot said what it said.

### Tools

| Tool | Purpose |
|---|---|
| `search_knowledge_base` | Top-k retrieval over heading-aware Markdown chunks |
| `check_availability` | Free slots for a service on a date, with the doctors available |
| `book_appointment` | Validated booking (re-checks the slot under a lock) |
| `list_my_appointments` / `cancel_appointment` | Scoped to the sender's phone number |
| `capture_lead` | Saves locally, then best-effort syncs to Google Sheets |
| `handoff_to_human` | Flags the conversation for staff and silences the bot |

Arguments are validated with Pydantic, and the tool JSON schemas are generated from the same models. Validation errors and scheduling errors ("clinic closed on Sunday", "slot just taken") go back to the model as `{"error": ...}` so it can recover in the conversation.

## Design decisions

- **The LLM decides intent, plain code decides feasibility.** Scheduling is deterministic Python, so a hallucinated time slot can never reach the database.
- **Safety-critical paths don't depend on the model.** Emergencies are caught by a keyword guardrail before the LLM runs, and an LLM outage produces a polite reply plus a handoff instead of silence.
- **Identity comes from the channel, not the prompt.** The customer's phone number is injected from the WhatsApp payload, so a prompt injection can't read or cancel someone else's booking.
- **Idempotent webhook.** Meta delivers at least once; message-id dedup makes processing exactly-once from the customer's point of view.
- **RAG sized to the problem.** A clinic FAQ is ~30 chunks, so brute-force cosine similarity in numpy takes microseconds and needs no vector DB. Embeddings are cached on disk and re-computed only when the content or the model changes.
- **Integrations are best-effort.** The database is the source of truth. If Google Sheets is down, the lead is kept with `synced=false` and the conversation continues.
- **Everything is swappable.** LLM, embedder, transport and lead sink are interfaces, so tests run fully offline with a scripted LLM.

## Quickstart

```bash
git clone https://github.com/hamzaN1/whatsapp-ai-receptionist.git
cd whatsapp-ai-receptionist
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,sheets]"
cp .env.example .env          # add your OPENAI_API_KEY
```

**Chat in the terminal** (no WhatsApp needed; tool calls are printed as they happen):

```bash
python -m receptionist.cli
```

**Run the server + dashboard:**

```bash
make dev                      # http://localhost:8000/admin  (admin / change-me)
```

Open **Playground** in the dashboard to chat from the browser. Playground messages go through exactly the same pipeline as WhatsApp.

**With Docker:**

```bash
docker compose up --build
```

### Connecting a real WhatsApp number

1. Create an app at [developers.facebook.com](https://developers.facebook.com/) and add the **WhatsApp** product. The test number Meta provides is enough.
2. Copy the **access token**, **phone number ID** and **app secret** into `.env`.
3. Expose your server, e.g. `ngrok http 8000`.
4. In *WhatsApp → Configuration*, set the callback URL to `https://<your-host>/webhook` and the verify token to your `WHATSAPP_VERIFY_TOKEN`, then subscribe to the **messages** field.
5. Message the test number from your phone.

### Google Sheets lead sync (optional)

Create a Google Cloud service account, download its JSON key, share your sheet with the service account's email (Editor), and set `GOOGLE_SHEETS_ID` and `GOOGLE_SERVICE_ACCOUNT_FILE`.

## Customising for another business

The clinic itself is just data:

- `data/clinic.json`: name, hours, services (duration, price), staff and their working days
- `data/knowledge/*.md`: anything the bot should know. Edit and restart; only changed content is re-embedded.

Switching to a salon, real-estate agency or restaurant means editing these files and the persona section of `receptionist/agent/prompts.py`.

## Testing & evals

```bash
make test     # 46 offline tests: scheduler, RAG, agent loop, webhook, dashboard
make evals    # behavioural evals against the real model (needs OPENAI_API_KEY)
```

**Unit tests** use a scripted LLM to check the plumbing deterministically: the booking flow, tool error recovery, handoff silencing, the emergency bypass, LLM outages, the step limit, webhook signatures, retry deduplication and lead-sync failure.

**Evals** (`evals/scenarios.json`) run the *real* model against 10 scenarios with a frozen clock. They check that it uses tools instead of guessing, never books without confirmation, answers Arabic in Arabic, captures leads, hands off insurance-policy questions, and doesn't fall for prompt injection. Each scenario prints PASS/FAIL with the tools used and the reasons for any failure, so prompt or model changes can be compared run to run:

```bash
python evals/run_evals.py --model gpt-4.1-mini
python evals/run_evals.py --only booking --json
```

## Project layout

```
receptionist/
├── agent/          # agent loop, tools + schemas, prompt, guardrails, LLM interface
├── channels/       # WhatsApp Cloud API: webhook parsing, signatures, sending
├── integrations/   # Google Sheets lead sink
├── rag/            # markdown chunker, embedders (OpenAI / offline), vector store
├── web/            # FastAPI app, webhook routes, admin dashboard (Jinja2)
├── clinic.py       # clinic config + deterministic scheduler
├── service.py      # conversation orchestration (dedupe, locks, handoff, persistence)
├── container.py    # dependency wiring
└── cli.py          # terminal chat
data/               # clinic.json + knowledge base (demo data)
evals/              # real-model behavioural evals
tests/              # offline test suite
```

## Roadmap

- Message debouncing: merge bursts like "hi" / "I want" / "a cleaning" into one turn
- WhatsApp template messages for appointment reminders 24 hours before
- Interactive list/button messages for picking a time slot
- Voice-note transcription (Whisper) so audio messages work too
- Postgres + a job queue for multi-instance deployments

## License

MIT. Al Noor Dental Clinic and all of its data are fictional.
