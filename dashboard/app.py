"""
ClinicalPulse - Plotly Dash Dashboard

A dark-themed dashboard with four pages: an Overview of the processed
trial dataset, an interactive Prediction Explorer, a live Real-Time Feed
of Kafka-scored trial updates, and a Model Performance comparison.

Talks to api/main.py for everything except the Prediction Explorer, which
calls ml.predict.predict_trial_outcome() directly in-process — there's no
API endpoint for scoring an arbitrary (not-yet-stored) trial, since this
dashboard is itself just another Python process able to reuse that
function, same as the Kafka consumer does.

Usage:
    python -m dashboard.app
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional

import dash_bootstrap_components as dbc
import pandas as pd
import plotly.graph_objects as go
import requests
from dash import Dash, Input, Output, State, dash_table, dcc, html
from dotenv import load_dotenv
from plotly.subplots import make_subplots

from ml.predict import predict_trial_outcome

load_dotenv()

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger("clinicalpulse.dashboard")

API_BASE_URL = os.getenv("CLINICALPULSE_API_BASE_URL", "http://localhost:8000")

SPONSOR_CLASS_OPTIONS = [
    {"label": "NIH", "value": 0},
    {"label": "FED", "value": 1},
    {"label": "OTHER_GOV", "value": 2},
    {"label": "INDIV", "value": 3},
    {"label": "INDUSTRY", "value": 4},
    {"label": "NETWORK", "value": 5},
    {"label": "OTHER", "value": 6},
]
ENROLLMENT_BUCKET_OPTIONS = [{"label": b, "value": b} for b in ("small", "medium", "large")]

SUCCESS_COLOR = "#00cc96"
FAILURE_COLOR = "#ef553b"
ACCENT_COLOR = "#636efa"

app = Dash(__name__, external_stylesheets=[dbc.themes.CYBORG], suppress_callback_exceptions=True)
app.title = "ClinicalPulse"


def api_get(path: str, params: Optional[Dict[str, Any]] = None) -> Any:
    """GETs from the FastAPI backend, logging and returning an empty result on failure."""
    try:
        response = requests.get(f"{API_BASE_URL}{path}", params=params, timeout=10)
        response.raise_for_status()
        return response.json()
    except requests.RequestException:
        logger.exception("Failed to call API %s", path)
        return None


def kpi_card(title: str, value: str, color: str = "light") -> dbc.Card:
    return dbc.Card(
        dbc.CardBody(
            [
                html.H6(title, className="card-subtitle text-muted mb-2"),
                html.H2(value, className=f"card-title text-{color}"),
            ]
        ),
        className="text-center shadow-sm h-100",
    )


# --- Overview page ---


def render_overview() -> html.Div:
    stats = api_get("/stats/overview")
    if not stats:
        return dbc.Alert(
            "Couldn't reach the API — is `uvicorn api.main:app` running?", color="danger", className="mt-3"
        )

    total = stats.get("total_trials", 0)
    rate = stats.get("overall_success_rate", 0.0)
    success_count = round(total * rate)
    failure_count = total - success_count

    cards = dbc.Row(
        [
            dbc.Col(kpi_card("Total Trials Processed", f"{total:,}"), width=4),
            dbc.Col(kpi_card("Predicted Successes", f"{success_count:,}", color="success"), width=4),
            dbc.Col(kpi_card("Predicted Failures", f"{failure_count:,}", color="danger"), width=4),
        ],
        className="mb-4 g-3",
    )

    gauge = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=rate * 100,
            number={"suffix": "%"},
            title={"text": "Overall Success Rate"},
            gauge={"axis": {"range": [0, 100]}, "bar": {"color": SUCCESS_COLOR}},
        )
    )
    gauge.update_layout(template="plotly_dark", height=300, paper_bgcolor="rgba(0,0,0,0)")

    phase_df = pd.DataFrame(stats.get("success_rate_by_phase", []))
    phase_fig = go.Figure()
    if not phase_df.empty:
        phase_fig.add_bar(
            x=[f"Phase {p}" for p in phase_df["phase"]], y=phase_df["success_rate"] * 100, marker_color=ACCENT_COLOR
        )
    phase_fig.update_layout(
        template="plotly_dark",
        title="Success Rate by Phase",
        yaxis_title="Success Rate (%)",
        height=350,
        paper_bgcolor="rgba(0,0,0,0)",
    )

    conditions_df = pd.DataFrame(stats.get("top_conditions", []))
    conditions_fig = go.Figure()
    if not conditions_df.empty:
        ordered = conditions_df.iloc[::-1]
        conditions_fig.add_bar(
            x=ordered["trial_count"], y=ordered["condition"], orientation="h", marker_color="#19d3f3"
        )
    conditions_fig.update_layout(
        template="plotly_dark", title="Top 10 Conditions by Volume", height=420, paper_bgcolor="rgba(0,0,0,0)"
    )

    sponsors_df = pd.DataFrame(stats.get("top_sponsors", []))
    sponsors_fig = go.Figure()
    if not sponsors_df.empty:
        ordered = sponsors_df.iloc[::-1]
        sponsors_fig.add_bar(
            x=ordered["success_rate"] * 100, y=ordered["sponsor"], orientation="h", marker_color=SUCCESS_COLOR
        )
    sponsors_fig.update_layout(
        template="plotly_dark",
        title="Top 10 Sponsors by Success Rate (min. 3 trials)",
        xaxis_title="Success Rate (%)",
        height=420,
        paper_bgcolor="rgba(0,0,0,0)",
    )

    return html.Div(
        [
            cards,
            dbc.Row(dbc.Col(dcc.Graph(figure=gauge)), className="mb-4"),
            dbc.Row(dbc.Col(dcc.Graph(figure=phase_fig)), className="mb-4"),
            dbc.Row(
                [
                    dbc.Col(dcc.Graph(figure=conditions_fig), md=6),
                    dbc.Col(dcc.Graph(figure=sponsors_fig), md=6),
                ]
            ),
        ]
    )


# --- Prediction Explorer page ---


def render_prediction_explorer() -> html.Div:
    form = dbc.Form(
        [
            dbc.Row(
                [
                    dbc.Col([dbc.Label("Phase"), dcc.Dropdown(
                        id="pe-phase",
                        options=[{"label": f"Phase {p}", "value": p} for p in (1, 2, 3, 4)],
                        value=2,
                        clearable=False,
                    )], md=6),
                    dbc.Col([dbc.Label("Sponsor Class"), dcc.Dropdown(
                        id="pe-sponsor-class", options=SPONSOR_CLASS_OPTIONS, value=4, clearable=False
                    )], md=6),
                ],
                className="mb-3",
            ),
            dbc.Row(
                [
                    dbc.Col([dbc.Label("Enrollment Count"), dbc.Input(
                        id="pe-enrollment-count", type="number", value=250, min=1
                    )], md=6),
                    dbc.Col([dbc.Label("Number of Locations"), dbc.Input(
                        id="pe-num-locations", type="number", value=10, min=0
                    )], md=6),
                ],
                className="mb-3",
            ),
            dbc.Row(
                [
                    dbc.Col([dbc.Label("Trial Duration (days)"), dbc.Input(
                        id="pe-trial-duration", type="number", value=540, min=0
                    )], md=6),
                    dbc.Col([dbc.Label("Enrollment Bucket"), dcc.Dropdown(
                        id="pe-enrollment-bucket", options=ENROLLMENT_BUCKET_OPTIONS, value="medium", clearable=False
                    )], md=6),
                ],
                className="mb-3",
            ),
            dbc.Row(
                [
                    dbc.Col(
                        [
                            dbc.Label("Historical Sponsor Success Rate"),
                            dcc.Slider(id="pe-sponsor-rate", min=0, max=1, step=0.01, value=0.6,
                                       marks={0: "0", 0.5: "0.5", 1: "1"}),
                        ],
                        md=6,
                    ),
                    dbc.Col(
                        [
                            dbc.Label("Condition Success Rate"),
                            dcc.Slider(id="pe-condition-rate", min=0, max=1, step=0.01, value=0.5,
                                       marks={0: "0", 0.5: "0.5", 1: "1"}),
                        ],
                        md=6,
                    ),
                ],
                className="mb-4",
            ),
            dbc.Button("Predict", id="pe-submit", color="primary", n_clicks=0),
        ]
    )

    return html.Div(
        dbc.Row(
            [
                dbc.Col(form, md=5),
                dbc.Col(dcc.Loading(html.Div(id="pe-results")), md=7),
            ]
        )
    )


@app.callback(
    Output("pe-results", "children"),
    Input("pe-submit", "n_clicks"),
    State("pe-phase", "value"),
    State("pe-enrollment-count", "value"),
    State("pe-trial-duration", "value"),
    State("pe-sponsor-class", "value"),
    State("pe-sponsor-rate", "value"),
    State("pe-condition-rate", "value"),
    State("pe-enrollment-bucket", "value"),
    State("pe-num-locations", "value"),
    prevent_initial_call=True,
)
def run_prediction(
    n_clicks: int,
    phase: int,
    enrollment_count: int,
    trial_duration_days: int,
    sponsor_class: int,
    sponsor_rate: float,
    condition_rate: float,
    enrollment_bucket: str,
    num_locations: int,
) -> Any:
    trial = {
        "phase": phase,
        "enrollment_count": enrollment_count,
        "trial_duration_days": trial_duration_days,
        "sponsor_class": sponsor_class,
        "historical_sponsor_success_rate": sponsor_rate,
        "condition_success_rate": condition_rate,
        "enrollment_bucket": enrollment_bucket,
        "num_locations": num_locations,
    }
    try:
        result = predict_trial_outcome(trial)
    except Exception:
        logger.exception("Prediction failed for trial %s", trial)
        return dbc.Alert("Prediction failed — see the dashboard server logs.", color="danger")

    probability = result["success_probability"]
    gauge = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=probability * 100,
            number={"suffix": "%"},
            title={"text": f"Success Probability ({result['model']})"},
            gauge={"axis": {"range": [0, 100]}, "bar": {"color": SUCCESS_COLOR if probability >= 0.5 else FAILURE_COLOR}},
        )
    )
    gauge.update_layout(template="plotly_dark", height=300, paper_bgcolor="rgba(0,0,0,0)")

    factors = result["top_risk_factors"]
    waterfall = go.Figure(
        go.Waterfall(
            orientation="v",
            measure=["absolute"] + ["relative"] * len(factors),
            x=["Baseline (50%)"] + [f["feature"] for f in factors],
            y=[0.5] + [f["shap_value"] for f in factors],
            decreasing={"marker": {"color": FAILURE_COLOR}},
            increasing={"marker": {"color": SUCCESS_COLOR}},
            totals={"marker": {"color": ACCENT_COLOR}},
        )
    )
    waterfall.update_layout(
        template="plotly_dark",
        title="Top 3 SHAP Risk Factors (contribution to success probability)",
        height=380,
        paper_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
    )

    return html.Div([dcc.Graph(figure=gauge), dcc.Graph(figure=waterfall)])


# --- Real-Time Feed page ---


def render_realtime_feed() -> html.Div:
    return html.Div(
        [
            html.P("Auto-refreshes every 5 seconds from streaming/consumer.py's output.", className="text-muted"),
            dcc.Interval(id="realtime-interval", interval=5000, n_intervals=0),
            html.Div(id="realtime-table-container"),
        ]
    )


@app.callback(Output("realtime-table-container", "children"), Input("realtime-interval", "n_intervals"))
def update_realtime_table(_n_intervals: int) -> Any:
    rows: Optional[List[Dict[str, Any]]] = api_get("/predictions/realtime", params={"limit": 50})
    if not rows:
        return dbc.Alert(
            "No real-time predictions yet. Start `python -m streaming.producer` and "
            "`python -m streaming.consumer` to see live predictions here.",
            color="secondary",
        )

    records = [
        {
            "trial_id": r["trial_id"],
            "timestamp": r["timestamp"],
            "probability": round(r["prediction_probability"], 4),
            "outcome": "SUCCESS" if r["predicted_outcome"] == 1 else "FAILURE",
            "top_risk_factors": ", ".join(f["feature"] for f in r["top_3_risk_factors"]),
        }
        for r in rows
    ]

    return dash_table.DataTable(
        data=records,
        columns=[
            {"name": c.replace("_", " ").title(), "id": c}
            for c in ("trial_id", "timestamp", "probability", "outcome", "top_risk_factors")
        ],
        style_as_list_view=True,
        style_header={"backgroundColor": "#1a1a1a", "color": "white", "fontWeight": "bold"},
        style_cell={"backgroundColor": "#222", "color": "white", "border": "1px solid #333", "padding": "8px"},
        style_data_conditional=[
            {"if": {"filter_query": '{outcome} = "SUCCESS"'}, "backgroundColor": "#113b25", "color": "#7CFFB2"},
            {"if": {"filter_query": '{outcome} = "FAILURE"'}, "backgroundColor": "#3b1111", "color": "#FF9B9B"},
        ],
        page_size=15,
    )


# --- Model Performance page ---


def render_model_performance() -> html.Div:
    data = api_get("/models/performance")
    if not data:
        return dbc.Alert("No trained models found — run `python -m ml.train` first.", color="secondary")

    champion = data["champion"]
    models = data["models"]
    names = [m["name"] for m in models]

    comparison_fig = go.Figure()
    for metric, color in (("accuracy", "#636efa"), ("f1", "#19d3f3"), ("roc_auc", SUCCESS_COLOR)):
        comparison_fig.add_bar(name=metric.upper(), x=names, y=[m[metric] for m in models], marker_color=color)
    comparison_fig.update_layout(
        barmode="group", template="plotly_dark", title="Model Comparison", height=400, paper_bgcolor="rgba(0,0,0,0)"
    )

    roc_fig = go.Figure()
    for m in models:
        roc_fig.add_scatter(
            x=m["roc_curve"]["fpr"], y=m["roc_curve"]["tpr"], mode="lines", name=f"{m['name']} (AUC={m['roc_auc']:.3f})"
        )
    roc_fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line={"dash": "dash", "color": "gray"}, name="Random")
    roc_fig.update_layout(
        template="plotly_dark",
        title="ROC Curves",
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        height=450,
        paper_bgcolor="rgba(0,0,0,0)",
    )

    cm_fig = make_subplots(rows=1, cols=len(models), subplot_titles=names)
    for i, m in enumerate(models, start=1):
        cm = m["confusion_matrix"]
        cm_fig.add_trace(
            go.Heatmap(
                z=cm,
                x=["Pred 0", "Pred 1"],
                y=["True 0", "True 1"],
                colorscale="Blues",
                showscale=False,
                text=cm,
                texttemplate="%{text}",
            ),
            row=1,
            col=i,
        )
    cm_fig.update_layout(template="plotly_dark", title="Confusion Matrices", height=350, paper_bgcolor="rgba(0,0,0,0)")

    fi_fig = make_subplots(rows=1, cols=len(models), subplot_titles=names)
    for i, m in enumerate(models, start=1):
        sorted_items = sorted(m["feature_importance"].items(), key=lambda kv: kv[1])
        fi_fig.add_trace(
            go.Bar(x=[v for _, v in sorted_items], y=[k for k, _ in sorted_items], orientation="h", marker_color=ACCENT_COLOR),
            row=1,
            col=i,
        )
    fi_fig.update_layout(
        template="plotly_dark",
        title="Feature Importance (mean |SHAP value|)",
        height=450,
        showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)",
    )

    return html.Div(
        [
            dbc.Alert(f"Champion model: {champion}", color="success", className="mb-3"),
            dcc.Graph(figure=comparison_fig),
            dcc.Graph(figure=roc_fig),
            dcc.Graph(figure=cm_fig),
            dcc.Graph(figure=fi_fig),
        ]
    )


# --- App shell ---

app.layout = dbc.Container(
    [
        html.H1("ClinicalPulse", className="my-4"),
        html.P("Clinical Trial Outcome Intelligence Dashboard", className="text-muted mb-4"),
        dbc.Tabs(
            [
                dbc.Tab(label="Overview", tab_id="overview"),
                dbc.Tab(label="Prediction Explorer", tab_id="predict"),
                dbc.Tab(label="Real-Time Feed", tab_id="realtime"),
                dbc.Tab(label="Model Performance", tab_id="performance"),
            ],
            id="tabs",
            active_tab="overview",
        ),
        html.Div(id="tab-content", className="mt-4"),
    ],
    fluid=True,
    className="bg-dark text-light",
    style={"minHeight": "100vh", "paddingBottom": "40px"},
)


@app.callback(Output("tab-content", "children"), Input("tabs", "active_tab"))
def render_tab(active_tab: str) -> Any:
    if active_tab == "overview":
        return render_overview()
    if active_tab == "predict":
        return render_prediction_explorer()
    if active_tab == "realtime":
        return render_realtime_feed()
    if active_tab == "performance":
        return render_model_performance()
    return html.Div()


def main() -> None:
    app.run(
        host=os.getenv("DASHBOARD_HOST", "0.0.0.0"),
        port=int(os.getenv("DASHBOARD_PORT", "8050")),
        debug=False,
    )


if __name__ == "__main__":
    main()
