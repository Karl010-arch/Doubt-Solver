# DoubtSpace Nexus

A full-stack, local-first AI learning workspace, evolved from the original Doubt-Solver. Community Q&A, private AI tutoring, study material retrieval, progress and quizzes share one application.

## Quick start on Windows

Extract the ZIP and ensure Python 3.10+ is on your PATH. Double-click:

| Launcher | Function |
| --- | --- |
| START-DEMO.bat | Seeded community sample database; create a new test account to try the private studio |
| START.bat | Blank personal workspace, no dependencies |
| START-MEDIA.bat | PDF and image OCR support (install Tesseract separately for OCR) |
| START-AI.bat | Install optional local AI model packages |
| START-ALL.bat | Install both AI and media packages |

Open http://127.0.0.1:8000. Keep the terminal open. Stop it with Ctrl+C before starting another launcher.

The no-install mode supports accounts, quizzes, all community tools, private UTF-8 text uploads, keyword-weighted RAG retrieval, and built-in reference explanations. No external API key is required.

## Use the learning studio

1. Register an account using a display name, an email address and a password of at least ten characters. No email is sent; this is a local identity.
2. Open **My materials**, upload a UTF-8 TXT/MD/CSV note, or use the media launcher for PDFs/images.
3. Open **AI tutor**, select Explain, Step by step, or Practice question, and ask about your notes. Relevant excerpts have source document names and chunk numbers.
4. Ask follow-up questions in the same conversation. Recent user questions influence retrieval and are included as model context.
5. Practice quizzes, accumulate learning points, view badges and suggested revision topics. Leaderboard visibility is off by default and can be enabled in Account settings.
6. Community questions and replies remain publicly anonymous, even after signing in.

## Optional model inference

The first semantic comparison may download all-MiniLM-L6-v2; the first generation may download google/flan-t5-base. The model runs on CPU by default. Install a compatible CUDA-enabled PyTorch build for GPU use and set DOUBT_DEVICE=0 before running the launcher. DOUBT_MODEL can select another compatible Hugging Face text-to-text checkpoint.

For no-install retrieval, answers consist of relevant excerpts rather than fabricated generated text. For full generation, local model quality varies; check explanations and sources. The RAG method uses overlapping text chunks and weighted lexical retrieval, not a vector database. Semantic embeddings remain optional for duplicate questions.

## PDF and image input

- Text-based PDFs: pypdf, maximum 60 pages.
- PNG, JPEG, WEBP: Pillow and Tesseract OCR; install Tesseract and add it to PATH.
- TXT, Markdown and CSV: UTF-8, no dependencies.
- Maximum file size 5 MB, extracted text capped at 80,000 characters, 20 documents per account.

OCR attempts to read screenshots and handwriting; it may fail on handwriting, diagrams, equations or low-resolution text. Scanned PDFs require OCR before upload. This is not a full vision-language model. Raw uploads are not stored; extracted text and conversation excerpts are in the database. Deleting materials does not delete old conversation excerpts; delete the relevant conversation too.

## FastAPI development adapter

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -r requirements-media.txt
$env:DOUBT_AI="0"
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --reload
```

The FastAPI adapter and Python standard-library server share the same service. SQLite is the default; backups can be made while the server is stopped. Data is created in data/; demo data uses a separate database. Existing compatible SQLite files from DoubtSpace Pro can be copied into data/doubts.sqlite3 while stopped, after taking a backup. The database schema migrates on startup. Old anonymous browser identities are not automatically transferred to accounts.

## PostgreSQL and deployment configuration

The included Dockerfile and compose.yaml build an ASGI app and PostgreSQL database. This is a deployment baseline, not a live or security-audited public deployment.

1. Install Docker and Docker Compose.
2. Copy .env.example to .env. Set a random URL-safe database password (letters/numbers) and the exact HTTPS public origin without trailing slash.
3. Configure a trusted reverse proxy on the host to terminate HTTPS and forward to localhost:8000.
4. Run `docker compose up --build -d`.
5. Verify the public HTTPS origin and secure-cookie login. PostgreSQL is internal to the Compose network; database data persists in a volume. The Compose app binds only to localhost.

For managed PostgreSQL, use requirements-cloud.txt and set DATABASE_URL to the provider's connection string, including appropriate TLS options. Keep NEXUS_PRODUCTION=1 and NEXUS_ORIGIN set to the exact HTTPS origin. Use one ASGI worker for the process-local rate limiting and AI lock; distributed deployments need shared limits and concurrency control. Do not commit real secrets. The Docker image installs PDF/OCR packages and starts in reference-only mode; model inference requires adding the AI requirements and provisioning adequate resources.

## Reporting and moderation

Signed-in users can report inappropriate community questions or answers. Administrators with database access can review reports:

```powershell
python moderate.py list
python moderate.py dismiss REPORT_ID
# After backup and review, remove reported content permanently:
python moderate.py remove REPORT_ID --confirm
```

For Compose use docker compose exec app python moderate.py list (or the equivalent dismiss/remove command); keep administrative access restricted.

## Security and production limitations

Included: salted PBKDF2 password hashing, random expiring HttpOnly/SameSite session cookies, Secure cookies in production mode, source access checks on private documents/conversations, logout invalidation, data validation, parameterized queries, request-size limits, basic process-local rate limits, same-origin checks and security headers. Leaderboard scores are educational, not cheat-proof or suitable for financial rewards.

Not included: email verification/reset, MFA, public abuse prevention at scale, distributed rate limits, malware scanning or sandboxed document parsing, formal security audit, monitoring/backups automation, account deletion/export workflow, or completed live deployment. Before exposing publicly, configure HTTPS, email verification, robust abuse moderation, database backups and encrypted storage as appropriate, and independently test the cloud stack and model/media dependencies. Keep the no-dependency server on localhost.

## Test suite

```powershell
python -m unittest discover -s tests -v
```

Tests cover duplicates, persistence, voting and answer acceptance, account registration/login/logout, password hashing, private document isolation, source retrieval, contextual conversation history, quiz point deduplication, leaderboard privacy, report submission, and HTTP validation. Optional model inference, OCR, PostgreSQL and Docker deployment need separate integration testing.

## Architecture

- frontend/index.html, style.css, nexus.css: responsive light/dark dashboard and learning studio.
- frontend/app.js, nexus.js: Q&A and private learning interactions.
- backend/store.py: community database.
- backend/platform.py: accounts, sessions, tutor, progress, reporting.
- backend/retrieval.py: bounded extraction, chunking and relevance ranking.
- backend/ai.py: optional local generation and semantic matching.
- backend/database.py: SQLite/managed PostgreSQL selection.
- run.py: zero-dependency localhost adapter.
- backend/main.py: FastAPI adapter.
- moderate.py: administrator report review.
- tests/: offline unit and HTTP integration tests.



## Groq Cloud AI (Render or any HTTPS host)

Create a key in https://console.groq.com/keys. Set these environment variables in the
hosting dashboard (never commit the key, put it in browser code, or share it publicly):

- `DOUBT_AI_PROVIDER=groq`
- `GROQ_API_KEY`: your secret Groq API key
- `GROQ_MODEL=openai/gpt-oss-20b` (optional; default)
- `DOUBT_AI=0` (keeps heavyweight local models disabled)
- `GROQ_MAX_PER_MINUTE=10` and `GROQ_MAX_PER_DAY=200` (optional defaults)

Redeploy, then check /health for ai_provider=groq and ai_enabled=true. Sign in and
test an unfamiliar public question; the result should say Groq AI. Built-in references
and previously saved answers continue to work. The cloud adapter uses Python's
standard library; no additional inference dependencies are required.

The server sends public question text, subject, and details to Groq on AI generation.
For the tutor, only the current question is sent; relevant private notes are retrieved
locally instead, and previous private messages are not sent. Teach users not to share
personal information. Quotas and account-level charges depend on your Groq plan;
use a free account for a demo and verify its limits. Application limits are process-local,
reset on restart, and do not replace provider-side billing/usage controls. Keep one
worker and use durable/shared quotas before scaling. Provider errors are handled without
exposing keys or upstream response bodies.
