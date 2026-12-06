"""Flask entry point for the Snow Day Predictor."""

from __future__ import annotations

import logging
from dataclasses import asdict

from flask import Flask, jsonify, render_template, request

from snowday.config import Config
from snowday.models import ProbabilityModel, RuleBasedModel, load_trained_model
from snowday.predictor import Prediction, predict
from snowday.summary import SummaryGenerator
from snowday.weather import WeatherServiceError, fetch_forecast


def create_app(config: Config | None = None, model: ProbabilityModel | None = None) -> Flask:
    config = config or Config.from_env()
    app = Flask(__name__)
    summaries = SummaryGenerator(config.gemini_api_key, config.gemini_model)
    model = model or load_trained_model(config.model_path) or RuleBasedModel()
    app.logger.info("Using %s probability model", model.source)

    @app.get("/")
    def home():
        return render_template("index.html")

    @app.get("/about")
    def about():
        return render_template("about.html")

    @app.post("/predict")
    def predict_route():
        if not config.tomorrow_api_key:
            return jsonify(error="Server is missing TOMORROW_API_KEY."), 503
        try:
            forecast = fetch_forecast(config.tomorrow_api_key, config.latitude, config.longitude, config.timezone)
        except WeatherServiceError:
            app.logger.exception("Forecast fetch failed")
            return jsonify(error="Unable to fetch the forecast right now. Please try again later."), 502

        predictions = predict(forecast, model)
        if not predictions:
            return jsonify(error="No forecast data is available for the morning commute window."), 502
        return jsonify([_serialize(p) for p in predictions])

    @app.post("/generate_summary")
    def generate_summary():
        data = request.get_json(silent=True) or {}
        conditions = data.get("conditions") or {}
        if not data.get("day"):
            return jsonify(error="Missing 'day' in request body."), 400

        summary = summaries.generate(
            day=str(data["day"]),
            low_temp=_fmt(conditions.get("min_temp_commute"), "°F"),
            wind_speed=_fmt(conditions.get("max_wind_commute"), " mph"),
            visibility=_fmt(conditions.get("min_visibility"), " mi"),
            precipitation=_fmt(conditions.get("precip_overnight"), " in"),
            snow=_fmt(conditions.get("snow_overnight"), " in"),
            ice=_fmt(conditions.get("freezing_precip"), " in"),
        )
        return jsonify(summary=summary)

    @app.errorhandler(404)
    def page_not_found(_error):
        return render_template("404.html"), 404

    return app


def _serialize(prediction: Prediction) -> dict:
    return {
        "day": prediction.date.strftime("%A (%b %d)"),
        "probability": prediction.probability,
        "interpretation": prediction.label,
        "source": prediction.source,
        "factors": prediction.factors,
        "conditions": {**asdict(prediction.features), "min_visibility": round(prediction.min_visibility, 1)},
    }


def _fmt(value: object, unit: str) -> str:
    try:
        return f"{float(value):g}{unit}"
    except (TypeError, ValueError):
        return "unknown"


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
app = create_app()

if __name__ == "__main__":
    app.run(debug=True)
