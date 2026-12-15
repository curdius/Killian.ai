# Killian

**Version 1.2.0**

An AI Engineering POC and exploration project connecting my two biggest passions: Software Engineering and Ultra Running.

A local AI training assistant for endurance athletes, integrating Garmin Personal API data, sports science research and coaching knowledge.

I built "Killian" to explore what a local language model could do with my Garmin training data. As a mountain and ultra runner, I wanted to go beyond the usual dashboards and ask questions about my training history, recovery and upcoming races, with access to sports science research when needed.

It is also a personal AI engineering project. The interesting part for me is the integration: retrieving the right data, doing the calculations in Python, deciding when to use an LLM, and giving the model enough context to produce a useful answer.

The project is an evolving environment for experimenting with local LLMs, Retrieval-Augmented Generation (RAG), tool calling, agentic reasoning, context engineering and deterministic data processing. Rather than working exclusively with artificial examples, I wanted to explore these concepts using real data and questions that are meaningful to me as an athlete.

## What it does

The application combines traditional training data exploration and visualization with an AI assistant capable of investigating historical training data, recovery, fitness evolution and scientific evidence.

### Today

The default application view provides a daily recovery dashboard based on Garmin health metrics.

Available information includes:

- Resting heart rate.
- Overnight HRV and seven-day HRV averages.
- Sleep duration and sleep score.
- Sleep stage distribution and visualization.
- Sleep respiration rate.
- Garmin running VO₂max.
- Body Battery, when available.
- Changes relative to previous measurements.

The dashboard supports navigation between historical dates, allowing the athlete to inspect recovery measurements from previous days.

Killian can generate a personalized recovery analysis using the selected day's physiological measurements, recent training load, athlete characteristics and scheduled workouts.

A daily recovery briefing can also be generated and played using local text-to-speech.

### Activity Exploration

Search and filter historical Garmin activities using:

- Date ranges.
- Sport types.
- Distance.
- Elevation gain.
- Sorting and pagination.

The activity grid provides access to available activity information, including:

- Activity name and associated structured workout name.
- Date and sport.
- Duration and distance.
- Elevation gain and loss.
- Heart rate.
- Perceived effort (RPE).
- Subjective activity feedback.
- Estimated Effective VO₂max for eligible activities.

Activities without an associated structured workout remain valid training records. Missing workout associations are distinguished from unsuccessful workout retrievals.

#### Effective VO₂max trend

An interactive visualization displays Effective VO₂max evolution across all eligible activities matching the current activity search filters.

The visualization includes:

- Individual activity VO₂max estimates plotted chronologically.
- A linear regression trend line.
- Interactive tooltips displaying activity date, name and estimated VO₂max.

The chart uses the complete filtered result set, independently of pagination.

The calculation is performed deterministically in Python and does not require LLM inference.

Effective VO₂max is a local fitness estimate, separate from Garmin's own VO₂max measurement. A configurable correction factor allows individual calibration. Trail running activities are excluded from this calculation because differences in terrain and elevation make comparisons with road running unreliable.

### Training Histogram

Explore weekly training history and changes in training composition over time.

The histogram provides aggregated information covering:

- Training duration.
- Distance.
- Elevation gain and loss.
- Aerobic activities.
- Strength training.
- Different sport types.

All training statistics are calculated in Python rather than by the language model.

### Weekly Calendar

View scheduled workouts and appointments from Garmin and Google Calendar in a unified weekly calendar.

The calendar helps relate completed training, scheduled workouts and other commitments.

Calendar integrations are read-only. Google Calendar availability can optionally be included in Killian's investigation context, subject to explicit user consent.

Upcoming race objectives are maintained separately in a local JSON configuration file.

### Killian — AI training assistant

Killian is available throughout the application as a floating, collapsible contextual assistant.

The panel automatically expands when a contextual action is available. On the Today screen, Killian offers a daily recovery analysis. The Ask Killian option is available from every application view.

The assistant panel adapts its dimensions to the generated content, allowing longer analytical answers to be displayed without navigating away from the current application view.

The last completed interaction is retained during the browser session. This is not yet a persistent conversation history or an agent memory system.

Killian can:

- Analyse daily recovery and training readiness.
- Investigate historical training volume and training composition.
- Compare different training periods.
- Investigate historical recovery and physiological changes.
- Explore relationships between training load and fitness evolution.
- Search for comparable historical workouts.
- Retrieve relevant scientific literature.
- Retrieve practical coaching knowledge.
- Consider upcoming races and scheduled workouts.
- Generate personalized training recommendations.

The Ask Killian interface provides an editable system prompt and controls over which contextual information and knowledge sources can be included in an investigation.

### Application settings

A centralized settings area provides access to:

- Local language model selection.
- Reasoning configuration.
- Context window size.
- Generation token budget.
- Investigation mode.
- Maximum investigation rounds and tool calls.
- Investigation time limits.
- Athlete characteristics and available body composition measurements.
- Sport-specific heart rate zones.
- Historical race results.
- Upcoming race objectives.

### Investigation console

The application includes an investigation console that makes the agent's execution observable.

Depending on the investigation, the console exposes:

- Context preparation.
- Model configuration.
- Investigation planning rounds.
- Selected tools.
- Tool arguments.
- Tool results.
- Retrieved scientific and coaching sources.
- Input and generated token counts.
- Execution times.
- Generation stop reasons.
- Errors, warnings and incomplete retrievals.

Tool inputs and outputs can be inspected individually.

The console is particularly useful for understanding why an investigation succeeded or failed, identifying unsupported conclusions, evaluating retrieval quality and measuring the performance of different models and inference configurations.

## How it works

The web application is written in Python using Flask. Garmin remains the source of truth for personal training data; the application keeps bounded caches in memory rather than maintaining a separate training database.

The architecture separates the user interface, personal data retrieval, deterministic calculations, knowledge retrieval and language model orchestration.

```mermaid
flowchart TD
    UI[Browser / Dashboard] --> APP[Flask application]

    APP --> G[Garmin Personal API]
    APP --> CAL[Calendar feeds and local race goals]
    APP --> METRICS[Deterministic training and fitness calculations]

    G --> CTX[Training, athlete and recovery context]
    CAL --> CTX
    METRICS --> CTX

    CTX --> AGENT[Killian coach]

    AGENT <--> LLM[Ollama / Local LLM]

    AGENT --> TOOLS[Activity, recovery and calendar tools]
    TOOLS --> APP

    AGENT --> LIT[Scientific literature retrieval]
    AGENT --> COACH[Coaching knowledge retrieval]

    LIT --> DB1[(Scientific literature ChromaDB)]
    COACH --> DB2[(Coaching knowledge ChromaDB)]

    AGENT --> PUB[PubMed]

    AGENT --> UI

    APP --> TTS[Recovery narration / Kokoro TTS]
    TTS --> UI
```

### Deterministic data processing

Training totals, date windows, per-sport statistics, weekly rates, fitness estimates and statistical comparisons are calculated in Python.

The language model is primarily responsible for investigating, interpreting and communicating the results rather than performing calculations that can be implemented deterministically.

Individual activity summaries can be retrieved on demand, so a long training history does not have to be included in every prompt.

This separation improves numerical reliability, reduces context consumption and allows relatively small local language models to investigate datasets that would otherwise be difficult to process.

### Context engineering

Context engineering is an important part of the project.

Rather than sending the entire athlete history to the language model, the application prepares structured contextual information appropriate to the selected assessment date.

Depending on the selected options, this may include:

- Current athlete profile and physiological characteristics.
- Sport-specific heart rate zones.
- Recent daily recovery measurements.
- Recent activity history.
- Seven-day and thirty-day training summaries.
- Scheduled workouts.
- Historical race results.
- Upcoming race objectives.

Recent context and historical information retrieved during an investigation are explicitly identified by their source, meaning and temporal scope.

For example, the default recent recovery context describes the selected day and the six preceding days. It should not be confused with historical recovery measurements retrieved for a six-month training investigation.

Historical data availability and retrieval status are also represented explicitly.

The objective is to improve the model's understanding of the supplied data through clearer data contracts, rather than relying exclusively on increasingly complex system prompts.

### Historical activity tools

Killian has access to two historical activity tools.

| Tool | Purpose |
| --- | --- |
| `search_activities` | Retrieve individual historical activities and their available measurements |
| `summarize_activity_history` | Calculate aggregated training statistics across historical periods |

Both tools support date ranges of up to 366 inclusive days.

Historical summaries support weekly, monthly and half-period grouping, allowing comparisons across different training phases.

The tools calculate training duration, distance, elevation, session counts, sport distribution and normalized weekly statistics.

#### Activity and workout name searches

The activity tools distinguish between recorded activity names and associated structured Garmin workout names.

Both fields support independent case-insensitive substring filters:

| Parameter | Purpose |
| --- | --- |
| `activity_contains` | Search recorded activity names |
| `workout_contains` | Search full associated structured workout names |

For example, a search for `lower body` can identify named strength training activities, while a search for `z4` can identify structured workouts containing that text.

The structured workout filter retrieves full linked workout names when necessary, rather than relying on potentially truncated activity titles.

Missing workout associations are distinguished from unresolved workout lookups. Incomplete retrievals are reported explicitly so the model can account for incomplete search coverage.

Workout names describe the associated training prescription or activity labeling; they do not establish that a particular intensity or interval structure was actually completed.

### Historical recovery tools

Historical recovery uses two complementary tools:

| Tool | Purpose | Maximum range |
| --- | --- | --- |
| `search_recovery` | Individual daily physiological measurements | 366 days |
| `summarize_recovery_history` | Aggregated historical recovery statistics | 366 days |

The summary tool uses the same date grouping as activity history, allowing the coach to compare training load and recovery over matching periods.

Garmin range endpoints supply available historical measurements, including:

- Resting heart rate.
- Overnight HRV.
- Sleep duration.
- Sleep score.
- Body weight.
- Garmin running VO₂max.
- Daily stress.
- Sleep respiration.
- Body Battery at wake, when available.

The tools calculate:

- Means.
- Medians.
- Standard deviations.
- Measurement coverage.
- Missing measurement counts.
- First and last individual measurements.
- Changes between individual measurements.
- Changes between aggregated period means.
- Percentage changes between period means.

Changes between period averages are explicitly separated from changes between individual first and last readings.

For example, the model receives a comparison structure containing:

```json
{
  "first_period_mean": 44.30,
  "last_period_mean": 39.13,
  "period_mean_change": -5.17,
  "period_mean_change_pct": -11.67
}
```

This allows the model to interpret changes without having to calculate them itself or confuse individual measurements with period averages.

Historical recovery retrieval uses bounded, account-specific in-memory caching.

Missing readings and failed retrieval ranges are reported, not interpolated or replaced with zero values.

Recovery trends provide evidence for interpretation, not proof of training adaptation or causation.

### Agent architecture and tool calling

The coach uses LangChain's Ollama integration for local inference and native tool calling.

The language model selects the tools and proposes their arguments. A Python orchestration layer validates and executes the requests.

The language model does not directly execute Python functions or obtain access to Garmin credentials.

The application controls:

- Available tools.
- Accepted arguments.
- Tool execution.
- Authentication.
- Context preparation.
- Investigation budgets.
- Error handling.
- Result processing.
- Personal data boundaries.

There are currently two execution modes.

#### Single-pass

The model selects the tools once, then generates an answer using the retrieved results.

This mode is suitable for relatively straightforward investigations where the required information can be identified before retrieval.

#### ReAct

The model can inspect tool results, request additional information, refine its investigation and correct rejected calls over several rounds.

A lightweight Python controller manages the investigation loop and enforces the available tools, call limits, context budget and investigation time budget.

```mermaid
flowchart TD
    Q[User question] --> CTX[Prepare initial context]

    CTX --> PLAN[LLM investigation planning]

    PLAN --> CHECK{Additional information required?}

    CHECK -->|Yes| VALIDATE[Validate tool request]

    VALIDATE --> EXEC[Execute Python tool]

    EXEC --> RESULT[Process structured tool result]

    RESULT --> BUDGET{Investigation budget available?}

    BUDGET -->|Yes| PLAN

    CHECK -->|No| ANSWER[Final answer synthesis]

    BUDGET -->|No| ANSWER

    ANSWER --> STREAM[Stream answer to browser]
```

The model can decide whether to retrieve historical training, recovery data, calendar information, scientific literature or coaching knowledge.

The current implementation uses a single language model for investigation planning and answer synthesis.

A multi-agent architecture and optional frontier-model orchestration remain areas for future experimentation.

### Retrieval-Augmented Generation (RAG)

Research retrieval combines semantic search over local ChromaDB collections with keyword-based PubMed queries.

Scientific literature and coaching knowledge are indexed separately because they represent different types of evidence.

#### Scientific literature

The scientific collection contains eligible open-access articles retrieved from Europe PMC.

The ingestion pipeline retrieves articles, extracts their text, divides it into searchable chunks, generates embeddings and stores the results in a local vector database.

The model can retrieve relevant passages during an investigation and use them to support its interpretation of physiological responses and training principles.

#### Coaching knowledge

A separate vector database contains locally supplied coaching documents, including material from Uphill Athlete.

The coaching ingestion pipeline uses PyMuPDF to extract text and document structure from PDFs, including headings, sections and page information.

Coaching knowledge provides practical perspectives on endurance training, mountain running, training progression and recovery management.

#### PubMed

PubMed provides an additional online research retrieval tool.

Only generic scientific topics are sent to public research services. Personal athlete information and Garmin measurements are not included in PubMed tool queries.

#### Embedding and retrieval pipeline

```mermaid
flowchart TD
    SCI[Europe PMC articles] --> EX1[Scientific text extraction]

    PDF[Local coaching PDFs] --> EX2[PyMuPDF extraction]

    EX1 --> CH1[Scientific text chunking]
    EX2 --> CH2[Coaching text chunking]

    CH1 --> EMB[MiniLM sentence embeddings]
    CH2 --> EMB

    EMB --> DB1[(Scientific literature collection)]
    EMB --> DB2[(Coaching knowledge collection)]

    QUERY[Agent retrieval request] --> QE[Query embedding]

    QE --> DB1
    QE --> DB2

    DB1 --> PASSAGES[Retrieved passages and metadata]
    DB2 --> PASSAGES

    PASSAGES --> LLM[LLM interpretation and synthesis]
```

Both collections use the locally cached `all-MiniLM-L6-v2` embedding model.

Source metadata is retained so retrieved evidence can be associated with its original article or document.

Only retrieved evidence is eligible for citations. Citation checking verifies source identifiers, not the accuracy of every scientific claim or the model's interpretation of the source.

Retrieving relevant evidence and interpreting that evidence correctly remain two separate challenges.

### Local inference

Ollama provides the local language model runtime.

The application supports selecting an installed tool-capable model and configuring its inference parameters.

The default model is:

```text
ministral-3:8b
```

The project deliberately explores what relatively small local models can achieve when supported by deterministic tools, structured context and external knowledge retrieval.

Larger context windows and generation budgets can improve the model's ability to investigate complex questions, but they also increase inference time and memory requirements.

The investigation console provides visibility into these trade-offs.

### Local speech generation

Daily recovery briefings can be generated and converted to speech locally.

Kokoro TTS is used for speech synthesis, with eSpeak NG supporting the phonemization process.

The generated briefing can be played directly from the browser.

Speech generation does not require sending personal recovery information to an external text-to-speech service.

### Main technologies

| Technology | Purpose |
| --- | --- |
| Python 3.12 | Application logic and deterministic data processing |
| Flask | Local web application and API routes |
| HTML, CSS, JavaScript | Dashboard and assistant interface |
| Garmin Connect Personal API SDK | Personal training and health data |
| Ollama | Local LLM inference |
| LangChain | Model integration and native tool calling |
| ChromaDB | Local vector databases |
| Sentence Transformers | Text embeddings |
| `all-MiniLM-L6-v2` | Embedding model |
| Europe PMC | Open-access scientific literature ingestion |
| PubMed E-utilities | Online scientific research retrieval |
| PyMuPDF | Coaching PDF extraction |
| Kokoro TTS | Local speech generation |
| eSpeak NG | Phonemization |
| pytest | Automated unit and regression testing |

## Getting started (macOS)

You will need Python 3.12, a local Ollama installation and an authorized Garmin Connect Personal API key for personal-data features.

eSpeak NG is needed for speech generation.

The application was developed on macOS; other platforms have not been tested here.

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

Credentials are read from environment variables first, then from plain-text files under `~/.config/garmin/`.

There are no embedded credentials or calendar URLs in the application configuration.

```bash
mkdir -p ~/.config/garmin

chmod 700 ~/.config/garmin

touch ~/.config/garmin/connect-personal-api-key

chmod 600 ~/.config/garmin/connect-personal-api-key
```

Put your own Garmin Personal API key in that file, without quotes.

Calendar integration is optional; create the relevant files below and put the corresponding private subscription URL in each one.

Use permission `600` for all secret files.

| Environment variable | File in `~/.config/garmin/` |
| --- | --- |
| `GARMIN_MAIN_USER_API_KEY` | `connect-personal-api-key` |
| `GARMIN_MAIN_USER_ICAL_URL` | `garmin-calendar-ical-url-main_user` |
| `GOOGLE_ICAL_URL` | `google-calendar-ical-url` |
| `GARMIN_OTHER_USER_API_KEY` | `connect-personal-api-key-other_user` |
| `GARMIN_OTHER_USER_ICAL_URL` | `garmin-calendar-ical-url-other_user` |
| `GARMIN_ICAL_URL` | `garmin-calendar-ical-url` |

The application supports two local profiles: `MAIN_USER` (the default) and `OTHER_USER`.

These are internal labels, not Garmin usernames.

To select the second profile, start the application with:

```bash
GARMIN_ACCOUNT=OTHER_USER python app.py
```

One account runs per process.

The Garmin calendar UI falls back to the shared `GARMIN_ICAL_URL` configuration if no account-specific feed is set.

To avoid mixing calendars, use account-specific feeds; Google Calendar is shared in the UI.

Google availability in the coach is restricted to the default profile and requires explicit opt-in.

### Run the application

```bash
python app.py
```

Open [http://127.0.0.1:5000/](http://127.0.0.1:5000/).

The Flask server is intended for local use only. Stop it before switching profiles.

Today is the default application view.

Open the global settings area and select **Killian settings** to choose an installed tool-capable model and adjust reasoning, context size, generation budget and investigation limits.

The default model is `ministral-3:8b`.

Larger models and longer contexts may require substantially more memory.

ReAct planning and answer synthesis use the selected generation budget; single-pass planning has a separate limit.

The investigation time limit is cooperative and does not include final answer generation.

### Optional environment settings

| Variable | Purpose |
| --- | --- |
| `KILLIAN_LLM_MODEL` | Default coach model |
| `RECOVERY_LLM_MODEL` | Recovery narration model |
| `RECOVERY_TTS_VOICE` | Kokoro voice (default `af_heart`) |
| `KILLIAN_VO2_CORRECTION_FACTOR` | Positive calibration factor for estimated Effective VO₂max; defaults to `1.12` for the main profile and `1.0` for the other profile |
| `KILLIAN_LIBRARY_DIR` | Override local literature and coaching storage directory |
| `NCBI_EMAIL`, `NCBI_API_KEY` | Optional PubMed API configuration |

### Race goals

Create `goals.json` in the project directory (`goals-other_user.json` for the second profile).

For example:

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

Use `trail_running` or `road_running` for the type.

Remove the `example` flag or set it to `false` for a real objective to be included in the coach context.

Refresh races from the global settings area after editing the file.

Personal goal files are not included in the repository.

## Research and coaching libraries (optional)

The repository includes the ingestion and retrieval code, not the populated vector databases.

Stop Flask before building or updating a collection.

### Scientific literature

```bash
python -m scripts.build_literature
```

This retrieves eligible open-access articles from Europe PMC, extracts and chunks the text, and stores normalized embeddings in ChromaDB.

The first run downloads the embedding model.

For a smaller initial corpus:

```bash
python -m scripts.build_literature --per-topic 0
```

To retry unsuccessful articles:

```bash
python -m scripts.build_literature --retry-failed
```

The default library location is:

```text
~/.config/garmin/literature/
```

PubMed abstract searches provide a separate online research tool and do not require building the full-text index.

### Coaching material

The second collection can index local coaching PDFs, including articles saved from Uphill Athlete.

Supply only documents you are entitled to process.

No source PDFs or extracted coaching content are distributed with this project.

To inspect the extraction process without generating embeddings:

```bash
python -m scripts.build_coaching /path/to/your/pdfs --dry-run
```

To ingest the documents:

```bash
python -m scripts.build_coaching /path/to/your/pdfs
```

Without an explicit path, the script looks for `2Inject/` at the project root (or the existing `2inject/` folder).

PDF parsing is designed for selectable text, not scanned documents.

The coaching retriever uses the same locally cached embedding model as the scientific library.

## Source layout

The application is organized into Python packages separating agent orchestration, tools, context preparation, activity calculations and the web interface.

```text
app.py
requirements.txt
README.md

killian/
    __init__.py

    agent/
        __init__.py
        killian_coach.py
        react_agent.py
        model_settings.py

    tools/
        __init__.py
        activity_tools.py
        recovery_tools.py
        calendar_tools.py
        literature_tool.py
        coaching_tool.py
        pubmed_tool.py

    context/
        __init__.py
        athlete_context.py
        race_context.py
        training_context.py

    activities/
        __init__.py
        activity_feedback.py
        activity_vo2max.py

    recovery_narrator.py

    web/
        __init__.py
        routes.py

        templates/
            index.html

        static/
            css/
                dashboard.css

            js/
                dashboard.js

scripts/
    __init__.py
    build_literature.py
    build_coaching.py

tests/
    Unit and regression tests
```

### Component responsibilities

| Component | Responsibility |
| --- | --- |
| `app.py` | Local Flask application entry point |
| `killian/agent/killian_coach.py` | Context integration, tool definitions, planning and answer synthesis |
| `killian/agent/react_agent.py` | Bounded iterative investigation and tool execution loop |
| `killian/agent/model_settings.py` | Model and inference configuration |
| `killian/tools/activity_tools.py` | Historical activity search, name filtering and aggregated training statistics |
| `killian/tools/recovery_tools.py` | Historical recovery retrieval, measurement coverage and deterministic comparisons |
| `killian/tools/calendar_tools.py` | Read-only calendar retrieval and availability |
| `killian/tools/literature_tool.py` | Scientific vector database retrieval |
| `killian/tools/coaching_tool.py` | Coaching knowledge vector database retrieval |
| `killian/tools/pubmed_tool.py` | Generic online scientific research queries |
| `killian/context/` | Athlete, race and training context preparation |
| `killian/activities/` | Activity feedback, Effective VO₂max calculations and trend analysis |
| `killian/recovery_narrator.py` | Daily recovery briefing and local speech generation |
| `killian/web/routes.py` | Flask routes, Garmin integration, caches and dashboard services |
| `killian/web/templates/` | HTML dashboard structure |
| `killian/web/static/` | Dashboard styling, interactions and visualizations |
| `scripts/` | Scientific literature and coaching document ingestion |
| `tests/` | Unit and regression tests |

## Testing

Run the tests in the virtual environment:

```bash
python -m pytest -q
```

As of version 1.2.0, the application has 111 passing automated tests.

The test suite covers areas including:

- Activity filtering and historical aggregation.
- Workout and activity name substring matching.
- Missing and empty workout handling.
- Activity feedback.
- Effective VO₂max calculations.
- VO₂max trend calculations.
- Historical recovery retrieval.
- Deterministic period comparisons.
- Missing measurement handling.
- Account-specific caching.
- Athlete and race context preparation.
- Calendar tools.
- Scientific literature retrieval.
- Coaching document extraction.
- Agent orchestration.
- Investigation and generation budgets.
- Flask application integration.

The tests use mocked external services and model responses.

They do not replace testing against a live Garmin account and an installed Ollama model.

## Example investigations

The following are examples of questions that can be investigated using the available personal data tools and knowledge repositories.

### Daily recovery

> Based on my current recovery measurements, recent training load and scheduled workouts, how should I approach today's training?

### Historical training comparison

> Compare my monthly training volume, elevation gain, training composition, fitness evolution and recovery metrics over the last six months.

### Physiological adaptation

> Investigate whether my physiological response suggests that I have been absorbing the increasing training load well, including whether my fitness responded to the load. Use your scientific literature and coaching knowledge repositories to support your interpretation.

### Workout-specific recovery

> Compare my resting heart rate and overnight HRV before and after workouts containing Z4 with activities containing Lower Body in their names over the last six months.

### Fitness evolution

> Compare my Effective VO₂max during comparable running sessions across two different training periods.

### Race preparation

> Considering my current training history, recovery and upcoming mountain ultra races, which aspects of my preparation may require additional attention?

These examples represent investigation scenarios rather than guarantees of correct or complete answers.

Complex questions may expose limitations in model reasoning, tool selection, numerical interpretation, context capacity or evidence retrieval.

## AI engineering exploration

Killian is not simply a training dashboard with an LLM attached.

The project is an environment for investigating several AI engineering challenges using real personal data.

These include:

- How much can a relatively small local language model achieve when supported by deterministic tools?
- Which calculations should be implemented in traditional code rather than delegated to a model?
- How should tools describe their capabilities and parameters?
- How can context structure improve model interpretation?
- When should an agent retrieve additional information?
- How can scientific evidence and practical coaching knowledge be combined?
- How can an agent recognize incomplete or insufficient evidence?
- How can investigation quality be improved without unnecessarily increasing context size?
- How can execution time, context consumption and answer quality be measured?
- When does a stronger language model provide sufficient benefit to justify external inference?

One of the interesting observations during development has been that providing tools and knowledge repositories to a model does not necessarily mean the model will use them appropriately.

Similarly, successful retrieval does not guarantee correct interpretation.

An agent may retrieve valid training statistics and scientific evidence while still producing unsupported conclusions, confusing different statistical measurements or failing to investigate alternative explanations.

These limitations are part of the motivation for the project.

The intention is to explore how improvements in architecture, tool design, context engineering and orchestration can influence the quality of an AI application, independently of simply increasing model size.

## Future exploration

Potential areas for future development and experimentation include:

### Multi-agent architecture

Explore specialized agents responsible for different aspects of an investigation:

- Training history and fitness analysis.
- Physiological recovery analysis.
- Scientific research retrieval.
- Coaching knowledge retrieval.
- Investigation planning and evidence evaluation.

Evaluate whether specialized agents provide measurable improvements over the current single-agent architecture.

### Hybrid local and frontier-model inference

Explore optional use of a stronger externally hosted model for investigation orchestration, reasoning or quality control.

Local inference should remain available independently.

External inference would require explicit user consent, clear personal data boundaries and configurable cost controls.

### Autonomous evidence retrieval

Improve the agent's ability to recognize when a question requires scientific or coaching knowledge, without requiring the athlete to explicitly request a particular retrieval tool.

Explore targeted retrieval based on patterns discovered during an investigation rather than relying exclusively on the original question.

### Deterministic physiological response analysis

Introduce tools that correlate historical activities with recovery measurements on surrounding dates.

For example, compare resting heart rate and overnight HRV responses before and after different types of endurance or strength workouts.

Perform date alignment, paired comparisons, variability calculations and measurement coverage analysis in Python.

### Historical body composition

Extend historical physiological analysis to additional available body composition measurements, where supported by Garmin.

### Context optimization

Investigate more compact representations of tool results and more selective inclusion of historical data in model context.

Explore separating complete human-inspectable tool results from the information required by the language model.

### Conversation history and memory

Explore persistent interaction history and controlled reuse of relevant previous investigations.

### Evidence grounding and evaluation

Improve the validation of AI-generated conclusions, numerical consistency and the relationship between retrieved evidence and cited claims.

## Version history

### v1.2.0 — December 15, 2026

- Redesigned application shell with four top-level navigation tabs.
- Today as the default application view.
- Floating, collapsible Killian contextual assistant.
- Adaptive assistant panel sizing.
- Browser-session retention of the last completed interaction.
- Centralized model, athlete and race settings.
- Preserved Garmin-style recovery and sleep visualizations.
- Interactive Effective VO₂max trend visualization.
- Deterministic linear regression across all eligible filtered activities.
- Activity point tooltips.
- Independent activity and structured workout substring searches.
- Improved tool and parameter descriptions.
- Explicit semantic and temporal context labeling.
- Historical daily recovery searches extended to 366 days.
- Improved handling of activities without structured workouts.
- Extended automated regression coverage.
- 111 passing automated tests.

### v1.1.0

- Restructured the application into modular Python packages.
- Separated Flask routes, HTML templates, CSS and JavaScript.
- Organized ingestion scripts and automated tests.
- Added historical recovery data retrieval.
- Added historical daily and aggregated recovery tools.
- Added deterministic recovery statistics.
- Added explicit measurement coverage and missing-data reporting.
- Added comparisons between aggregated period means.
- Integrated historical recovery tools into ReAct and single-pass investigation modes.

### v1.0.0

Initial public release.

- Local Garmin training and recovery dashboard.
- Activity exploration.
- Weekly training histogram.
- Garmin and Google Calendar integration.
- Athlete profile and race context.
- Local AI recovery analysis.
- Ask Killian.
- Historical activity tools.
- Single-pass and ReAct investigation modes.
- Scientific literature RAG.
- Coaching knowledge RAG.
- PubMed research retrieval.
- Local text-to-speech.
- Configurable local language models.
- Investigation console.

## Limitations and privacy

- Killian is a proof of concept, not a validated coaching or medical system.

- Local models can misinterpret data and research, produce unsupported conclusions, select inappropriate tools or fail to complete complex investigations within their resource limits.

- Providing access to scientific evidence does not guarantee scientifically valid interpretation.

- Activity summaries do not provide lap-level or interval-level performance, time in heart rate zones or raw heart rate samples.

- Activity and workout name matching does not establish which intensity was actually performed.

- Structured workout retrieval can be incomplete. Unresolved workout associations must not be interpreted as confirmed non-matches.

- Effective VO₂max is a local estimate, separate from Garmin's value, and excludes trail running. Historical fitness changes cannot be established from activity totals alone.

- Historical recovery measurements may be missing, sparse or incomplete. Physiological trends alone do not establish training adaptation, readiness or causation.

- Historical workout-to-recovery comparisons are not yet implemented as a dedicated deterministic statistical tool.

- The research corpus is selective, not a systematic literature review. Practical coaching material is not necessarily peer-reviewed evidence.

- Citation validation checks retrieved source identifiers, not whether every claim is supported by the cited passage.

- Personal context is processed by local inference. Internet access is still used for Garmin, configured calendar providers, public scientific queries and initial model downloads.

- PubMed tool queries use generic scientific topics rather than personal data.

- Calendar access is read-only. The absence of a recorded appointment does not confirm that an athlete is available.

- The last completed Killian interaction is retained within the browser session. This is not a permanent conversation history.

- Keep API keys, private calendar links, authentication caches (`instance/`), race goals, personal records, private PDFs and local vector databases out of Git.

- The application is not designed to be exposed as a public web service.

This is an independent personal project, not an official Garmin or Uphill Athlete product.
