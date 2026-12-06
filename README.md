# ❄️ Snow Day Calculator

[![CI](https://github.com/CodeByEx/snow-day-predictor/actions/workflows/ci.yml/badge.svg)](https://github.com/CodeByEx/snow-day-predictor/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![Flask](https://img.shields.io/badge/flask-3.1-lightgrey)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-orange)

A web app that predicts the chance of a weather-related school closure or delay over the next three days, built for Chenango Valley Central School District and the Binghamton, NY area.

A machine learning model, trained on four winters of historical weather labeled with real closure dates, scores the live forecast. Each prediction comes with the factors that drove it and an AI-written summary of commute conditions.

## Features

- **ML closure probabilities.** A logistic regression model, trained on years of hourly weather history labeled with real closure and delay dates, scores each upcoming school day.
- **Explainable predictions.** Every probability lists its top contributing factors (for example *Overnight snowfall* or *Freezing rain / ice*), taken from the model's coefficients.
- **One feature pipeline for training and serving.** Historical observations and live forecasts go through the same feature code, so the model sees identically built inputs in both cases.
- **Measured against a baseline.** Training reports leave-one-out ROC AUC and Brier score next to a hand-tuned rule-based baseline.
- **Graceful fallback.** If no trained model is present, the app uses the rule-based model and says so in the UI.
- **AI weather summaries.** Click a day for a short summary of travel conditions and what to wear, written by Google Gemini.

## How it works

```
                    TRAINING (offline)                                SERVING (per request)

 data/closures.csv ──┐                                       Tomorrow.io hourly forecast
 (closed / delayed)  │                                                  │
                     ▼                                                  ▼
 Open-Meteo archive ─► features.py ─► scikit-learn ─► model.joblib ─► features.py ─► probability
 (hourly history)      (per school day)  (CV + fit)                     (same code)    + top factors
                                                                                        + Gemini summary
```

### Features per school day

| Feature | Window | Why it matters |
| --- | --- | --- |
| Overnight snowfall | 6 PM the day before to 8:30 AM | Snow that hasn't been plowed before buses run |
| Overnight precipitation | same | Total storm intensity |
| Freezing rain / ice | same, hours at or below 32°F | Liquid precipitation on frozen roads (snow at about 10:1 removed) |
| Snow from the day before | the 24 hours before that | Lingering accumulation and drifting |
| Morning low | 6:00 to 8:30 AM | Extreme cold, black ice |
| Max wind | 6:00 to 8:30 AM | Blowing snow and wind chill |
| Wintry mix near freezing | overnight, hours at or below 36°F | The hills around Binghamton sit ~1,000 ft above the valley weather grid, so "rain" at 33–36°F there is often snow or sleet |

### Model

A `StandardScaler` followed by a strongly regularized `LogisticRegression` (C = 0.1). It's a deliberate choice for this problem:

- The dataset is small and imbalanced: 351 school days across four winters, with 12 closures or delays.
- It produces calibrated probabilities, which matter more here than raw accuracy.
- Each prediction can be explained exactly, as coefficient × standardized feature value.

### Results

Evaluated with leave-one-out cross-validation, which is deterministic and keeps the most training data when positives are rare:

| | ROC AUC ↑ | Brier score ↓ |
| --- | --- | --- |
| **Logistic regression** | **0.885** | 0.0278 |
| Rule-based baseline | 0.821 | 0.0267 |

The model ranks risky days noticeably better than the hand-written rules. Its probability calibration is on par with them. Accuracy isn't reported because with ~3% positive days, always predicting "school is open" would score 97%.

The biggest driver is precipitation near freezing. This was found through error analysis: three closures had no recorded snow, only heavy precipitation at 33–35°F, conditions that are snow or sleet at the district's higher elevations. Full metrics and coefficients are in [`models/snow_day_model.json`](models/snow_day_model.json).

## Getting started

### Prerequisites

- Python 3.11+
- A free [Tomorrow.io](https://app.tomorrow.io/development/keys) API key (required)
- A free [Google AI Studio](https://aistudio.google.com/apikey) API key (optional, for summaries)

### Setup

```bash
git clone https://github.com/CodeByEx/snow-day-predictor.git
cd snow-day-predictor

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements-dev.txt

cp .env.example .env             # then fill in your API keys
```

### Train the model

1. Add past closures and delays to [`data/closures.csv`](data/closures.csv), one row per date:

   ```csv
   date,event
   2023-01-23,delayed
   2023-03-14,closed
   2023-02-20,no_school
   ```

   Label **every** closure and delay for each winter you include. Every other weekday from November 15 to March 31 of those winters counts as a normal school day. Winter break, Thanksgiving, MLK Day and Presidents' Day are excluded automatically.

2. Train:

   ```bash
   python -m snowday.train
   ```

   This downloads hourly weather for each labeled winter from Open-Meteo (no key needed) and caches it locally in `data/weather_history.csv`. It then cross-validates, prints metrics alongside the rule-based baseline, and saves `models/snow_day_model.joblib`.

### Run

```bash
flask --app app run --debug
```

Open http://127.0.0.1:5000.

### Test and lint

```bash
pytest
ruff check . && ruff format --check .
```

## Configuration

All settings are environment variables, loaded from `.env` in development. See [`.env.example`](.env.example).

| Variable | Required | Default | Description |
| --- | --- | --- | --- |
| `TOMORROW_API_KEY` | Yes | — | Tomorrow.io forecast API key |
| `GEMINI_API_KEY` | No | — | Enables AI weather summaries |
| `GEMINI_MODEL` | No | `gemini-flash-lite-latest` | Gemini model used for summaries |
| `LATITUDE` / `LONGITUDE` | No | Binghamton, NY | Forecast location |
| `TIMEZONE` | No | `America/New_York` | Local timezone for the commute window |
| `MODEL_PATH` | No | `models/snow_day_model.joblib` | Trained model file |

## Project structure

```
├── app.py                  # Flask app factory and routes
├── snowday/
│   ├── config.py           # Environment-based configuration
│   ├── weather.py          # Tomorrow.io (forecast) and Open-Meteo (history) clients
│   ├── features.py         # Hourly weather → per-school-day features
│   ├── models.py           # Trained ML model and rule-based fallback
│   ├── predictor.py        # Forecast → day-by-day predictions
│   ├── train.py            # Training CLI: dataset, cross-validation, model export
│   └── summary.py          # Gemini weather summaries
├── data/closures.csv       # Labeled closure/delay dates
├── models/                 # Trained model and its metrics report
├── templates/              # Jinja templates (shared base layout)
├── static/                 # CSS, JavaScript, favicon
└── tests/                  # pytest suite
```

## API

| Method | Path | Description |
| --- | --- | --- |
| `POST` | `/predict` | Probabilities, factors and conditions for the next 3 days |
| `POST` | `/generate_summary` | AI summary for one day (send back a `/predict` item) |

Example `/predict` response:

```json
[
  {
    "day": "Monday (Dec 07)",
    "probability": 72,
    "interpretation": "High chance of delay or closure",
    "source": "ml",
    "factors": ["Overnight snowfall", "Cold morning temperatures"],
    "conditions": {
      "snow_overnight": 4.2,
      "precip_overnight": 0.38,
      "freezing_precip": 0.0,
      "snow_prior_day": 0.5,
      "min_temp_commute": 18.4,
      "max_wind_commute": 12.1,
      "precip_near_freezing": 0.21,
      "min_visibility": 1.2
    }
  }
]
```

## Deployment

The included `Procfile` runs the app with Gunicorn (`web: gunicorn app:app`) on Heroku, Render, Railway and similar platforms. Set the environment variables in your host's dashboard, and commit the trained model files in `models/` so the app can load them.

## Limitations

- The model learns from historical *observations* but predicts from *forecasts*, so forecast error carries straight into the probability.
- Closure decisions also depend on things weather data can't see, such as road crews, building problems and neighboring districts.
- This is an independent project and isn't affiliated with Chenango Valley CSD. Always check official district announcements.
