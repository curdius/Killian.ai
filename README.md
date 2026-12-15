## What it does

The application is organized into four main views:

- **Today:** Daily recovery dashboard with resting heart rate,
  overnight HRV, sleep stages, sleep score, running VO₂max,
  Body Battery and other available Garmin metrics.
- **Activity Exploration:** Search and filter Garmin activities
  by date, sport, distance and elevation. Inspect workout names,
  heart rate, perceived effort and subjective feedback.
  Explore Effective VO₂max evolution through an interactive
  chart with individual activity estimates and a regression
  trend line across all matching activities.
- **Histogram:** Review weekly training volume, distance,
  elevation gain and loss, and strength training sessions.
- **Weekly Calendar:** View scheduled workouts and appointments
  from Garmin and Google Calendar.

### Killian — AI training assistant

Killian is available throughout the application as a floating,
collapsible contextual assistant.

- Analyse daily recovery and generate training recommendations.
- Listen to recovery briefings using local text-to-speech.
- Ask questions about training history, recovery, fitness
  evolution and upcoming races.
- Search activities using case-insensitive substring matching
  against activity names or full linked workout names.
- Investigate up to 366 days of activity and recovery history,
  including individual daily measurements and aggregated
  period comparisons.
- Retrieve relevant scientific literature and coaching knowledge
  from separate local vector databases, with optional PubMed
  research.
- Stream answers and inspect the agent's investigation through
  a console showing tool calls, arguments, results, token
  consumption and execution times.
- Retain the last completed interaction during the browser
  session.

Model configuration, inference parameters, athlete data,
heart rate zones, race history and upcoming race goals are
accessible through centralized application settings.
