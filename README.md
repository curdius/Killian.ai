# Killian

An AI Engineering POC and exploration project connecting my two passions: software engineering and ultra running. A local AI training assistant for endurance athletes, integrating Garmin Personal API data, sports science research and coaching knowledge.**v1.1.0**

This project connects by 2 biggest passions: Software Engineering and Ultra Running. 

I built "Killian" to explore what a local language model could do with my Garmin training data. As a mountain and ultra runner, I wanted to go beyond the usual dashboards and ask questions about my training history, recovery and upcoming races, with access to sports science research when needed.

It is also a personal AI engineering project. The interesting part for me is the integration: retrieving the right data, doing the calculations in Python, deciding when to use an LLM, and giving the model enough context to produce a useful answer.

## What it does

- Search and filter Garmin activities by date, sport, distance and elevation. Inspect workout names, heart rate, perceived effort and subjective feedback when available.
- Review weekly training volume, distance, elevation gain and loss, and strength sessions.
- Browse daily recovery data (resting HR, HRV, sleep, running VO₂max and other available Garmin metrics), athlete settings and race history.
- View scheduled workouts and appointments in a weekly Garmin and Google calendar. Keep upcoming race goals in a local JSON file.
- Generate a daily recovery briefing and listen to it using local text-to-speech.
- Ask Killian questions about training, compare historical periods, and retrieve relevant research or local coaching material. Answers and tool activity are streamed to the browser.

## How it works

The web application is written in Python using Flask. Garmin remains the source of truth for personal training data; the application keeps bounded caches in memory rather than maintaining a separate training database.

```mermaid
flowchart TD
    UI[Browser] --> APP[Flask application]
    APP --> G[Garmin Personal API]
    APP --> CAL[Calendar feeds and local race goals]
    APP --> CTX[Training and recovery context]
    CTX --> AGENT[Killian coach]
    AGENT <--> LLM[Ollama / local LLM]
    AGENT --> TOOLS[Activity, recovery and calendar tools]
    TOOLS --> APP
    AGENT --> RAG[Local literature and coaching retrieval]
    RAG --> DB[(ChromaDB)]
    AGENT --> PUB[PubMed]
    AGENT --> UI
    APP --> TTS[Recovery narration / Kokoro TTS]
    TTS --> UI
```

Training totals, date windows, per-sport statistics and weekly rates are calculated in Python. The LLM interprets the results rather than calculating the statistics itself. Individual activity summaries can be retrieved on demand, so a long training history does not have to be included in every prompt.

Historical recovery uses two tools: `search_recovery` for up to 366 days of individual daily readings, and `summarize_recovery_history` for up to 366 days grouped by weeks, months or halves. The latter uses the same date grouping as activity history, so the coach can compare training load and recovery over matching periods. Garmin range endpoints supply resting HR, overnight HRV, sleep, weight, running VO₂max and available stress, respiration and wake Body Battery readings. The tools calculate means, medians, variability and measurement coverage in Python, with bounded, account-specific in-memory caching. The summary also returns the change between the first and last group means, separately from changes between individual readings. Missing readings and failed ranges are reported, not filled in. Recovery trends are evidence for interpretation, not proof of training adaptation or causation.

The coach uses LangChain's Ollama integration for local inference and native tool calling. There are two execution modes:

- **Single-pass:** the model selects the tools once, then generates an answer using the results.
- **ReAct:** the model can inspect tool results, request further information and correct rejected calls over several rounds. A small Python controller enforces the available tools, call limits, context budget and investigation time budget.

Research retrieval combines semantic search over local ChromaDB collections (MiniLM embeddings) with keyword-based PubMed queries. Scientific literature and coaching material are indexed separately. Only the retrieved evidence is eligible for citations; citation checking verifies source identifiers, not the accuracy of every claim.

### Main technologies

Python 3.12, Flask, Garmin Connect Personal API SDK, Ollama, LangChain, ChromaDB, Sentence Transformers (`all-MiniLM-L6-v2`), Europe PMC, PubMed E-utilities, PyMuPDF, Kokoro TTS and eSpeak NG.

## Getting started (macOS)

You will need Python 3.12, a local Ollama installation and an authorized Garmin Connect Personal API key for personal-data features. eSpeak NG is needed for speech generation. The application was developed on macOS; other platforms have not been tested here.

Install [Ollama](https://ollama.com/) and start the application (or run `ollama serve` if it is not already running).

From the repository directory:

```bash
brew install python@3.12 espeak-ng
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
ollama pull ministral-3:8b
```

### Configure Garmin and calendars

Credentials are read from environment variables first, then from plain-text files under `~/.config/garmin/`. There are no embedded credentials or calendar URLs in the application configuration.

```bash
mkdir -p ~/.config/garmin
chmod 700 ~/.config/garmin
touch ~/.config/garmin/connect-personal-api-key
chmod 600 ~/.config/garmin/connect-personal-api-key
```

Put your own Garmin Personal API key in that file, without quotes. Calendar integration is optional; create the relevant files below and put the corresponding private subscription URL in each one. Use permission `600` for all secret files.

| Environment variable | File in `~/.config/garmin/` |
| --- | --- |
| `GARMIN_MAIN_USER_API_KEY` | `connect-personal-api-key` |
| `GARMIN_MAIN_USER_ICAL_URL` | `garmin-calendar-ical-url-main_user` |
| `GOOGLE_ICAL_URL` | `google-calendar-ical-url` |
| `GARMIN_OTHER_USER_API_KEY` | `connect-personal-api-key-other_user` |
| `GARMIN_OTHER_USER_ICAL_URL` | `garmin-calendar-ical-url-other_user` |
| `GARMIN_ICAL_URL` | `garmin-calendar-ical-url` |

The application supports two local profiles: `MAIN_USER` (the default) and `OTHER_USER`. These are internal labels, not Garmin usernames. To select the second profile, start the application with `GARMIN_ACCOUNT=OTHER_USER python app.py`. One account runs per process. The Garmin calendar UI falls back to the shared `GARMIN_ICAL_URL` configuration if no account-specific feed is set. To avoid mixing calendars, use account-specific feeds; Google Calendar is shared in the UI. Google availability in the coach is restricted to the default profile and requires explicit opt-in.

### Run the application

```bash
python app.py
```

Open [http://127.0.0.1:5000/](http://127.0.0.1:5000/). The Flask server is intended for local use only. Stop it before switching profiles.

Open **Killian settings** to select an installed tool-capable model and adjust reasoning, context size, generation budget and investigation limits. The default model is `ministral-3:8b`. Larger models and longer contexts may require substantially more memory. ReAct planning and answer synthesis use the selected generation budget; single-pass planning has a separate limit. The investigation time limit is cooperative and does not include final answer generation.

Optional environment settings:

| Variable | Purpose |
| --- | --- |
| `KILLIAN_LLM_MODEL` | Default coach model |
| `RECOVERY_LLM_MODEL` | Recovery narration model |
| `RECOVERY_TTS_VOICE` | Kokoro voice (default `af_heart`) |
| `KILLIAN_VO2_CORRECTION_FACTOR` | Positive calibration factor for estimated effective VO₂max; defaults to `1.12` for the main profile and `1.0` for the other profile |
| `KILLIAN_LIBRARY_DIR` | Override local literature and coaching storage directory |
| `NCBI_EMAIL`, `NCBI_API_KEY` | Optional PubMed API configuration |

### Race goals

Create `goals.json` in the project directory (`goals-other_user.json` for the second profile). For example:

```json
[
  {
    "name": "Example trail race",
    "date": "2027-06-15",
    "type": "trail_running",
    "distance_km": 50,
    "elevation_gain_m": 2500,
    "priority": "B",
    "notes": "Example only",
    "example": true
  }
]
```

Use `trail_running` or `road_running` for the type. Remove the `example` flag or set it to `false` for a real objective to be included in the coach context. Refresh races after editing the file. Personal goal files are not included in the repository.

## Research and coaching libraries (optional)

The repository includes the ingestion and retrieval code, not the populated vector databases. Stop Flask before building or updating a collection.

### Scientific literature

```bash
python -m scripts.build_literature
```

This retrieves eligible open-access articles from Europe PMC, extracts and chunks the text, and stores normalized embeddings in ChromaDB. The first run downloads the embedding model. For a smaller initial corpus, use `python -m scripts.build_literature --per-topic 0`. Use `python -m scripts.build_literature --retry-failed` to retry unsuccessful articles.

The default library location is `~/.config/garmin/literature/`. PubMed abstract searches provide a separate online research tool and do not require building the full-text index.

### Coaching material

The second collection can index local coaching PDFs, including articles saved from Uphill Athlete. Supply only documents you are entitled to process. No source PDFs or extracted coaching content are distributed with this project.

```bash
python -m scripts.build_coaching /path/to/your/pdfs --dry-run
python -m scripts.build_coaching /path/to/your/pdfs
```

The dry run inspects text extraction without creating embeddings. Without an explicit path, the script looks for `2Inject/` at the project root (or the existing `2inject/` folder). PDF parsing is designed for selectable text, not scanned documents. The coaching retriever uses the same locally cached embedding model as the scientific library.

## Source layout

```text
app.py                  Local Flask entry point
killian/
    agent/              Model settings and agent orchestration
    tools/              Agent tools and research retrieval
    context/            Athlete, race and training context
    activities/         Activity metrics and feedback
    recovery_narrator.py
    web/
        routes.py       Flask routes and dashboard services
        templates/      Jinja HTML
        static/         CSS and JavaScript
scripts/                Literature and coaching ingestion
tests/                  Unit and regression tests
```

Run the tests in the virtual environment:

```bash
python -m pytest -q
```

The tests use mocked external services and model responses. They do not replace testing against a live Garmin account and an installed Ollama model.

## Limitations and privacy

- Killian is a proof of concept, not a validated coaching or medical system. Local models can misinterpret data and research, and may fail to complete complex investigations within their resource limits.
- Activity summaries do not provide lap-level or interval-level performance, time in HR zones or raw heart-rate samples. Effective VO₂max is a local estimate, separate from Garmin's value, and excludes trail running. Historical fitness changes cannot be established from activity totals alone.
- The research corpus is selective, not a systematic literature review. Practical coaching material is not necessarily peer-reviewed evidence.
- Personal context is processed by local inference. Internet access is still used for Garmin, configured calendar providers, public scientific queries and initial model downloads. PubMed tool queries use predefined generic topics rather than personal data.
- Keep API keys, private calendar links, authentication caches (`instance/`), race goals, personal records, private PDFs and local vector databases out of Git. The application is not designed to be exposed as a public web service.

This is an independent personal project, not an official Garmin or Uphill Athlete product.
