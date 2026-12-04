"""Streamlit app: Breaking Down NFL Decision Making."""
import json
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Breaking Down NFL Decision Making", layout="wide")

# Find the folder that holds the data files, wherever it was uploaded
_found = next(Path(__file__).parent.rglob("metrics.json"), None)
DATA_DIR = _found.parent if _found else Path("data")


@st.cache_data
def load_data():
    """Load precomputed results created by the analysis notebooks."""
    fourth = pd.read_csv(DATA_DIR / "fourth_down_results.csv.gz")
    fourth["distance_bucket"] = pd.cut(
        fourth["ydstogo"], [0, 1, 3, 6, 10, 100],
        labels=["1", "2-3", "4-6", "7-10", "11+"])
    teams = pd.read_csv(DATA_DIR / "team_summary.csv")
    heat = pd.read_csv(DATA_DIR / "pass_rate_heatmap.csv", index_col=0)
    coefs = pd.read_csv(DATA_DIR / "runpass_coefficients.csv")
    with open(DATA_DIR / "metrics.json") as f:
        metrics = json.load(f)
    return fourth, teams, heat, coefs, metrics


@st.cache_resource
def load_model():
    """Load the trained run/pass model."""
    return joblib.load(DATA_DIR / "runpass_model.joblib")


fourth, teams, heat, coefs, m = load_data()

st.title("Breaking Down NFL Decision Making")
st.caption("By Daniel Adefolarin and Gavin Ananian | DS 201 Final Project")

tab_overview, tab_runpass, tab_fourth, tab_teams, tab_insights = st.tabs(
    ["Overview", "Run/Pass Predictor", "4th-Down Explorer",
     "Team Comparison", "Key Insights"])

# ---------------------------------------------------------------- Overview
with tab_overview:
    st.header("Problem Statement")
    st.write(
        "Play calling is one of the most criticized parts of football. We ask "
        "two questions: (1) Can the game situation alone predict whether an "
        "offense will run or pass? (2) How often do coaches' fourth-down "
        "choices (go for it, punt, field goal) differ from the option a "
        "win-probability model rates highest?")

    st.header("Data Source")
    st.write(
        "NFL play-by-play data from **nflverse** (loaded in Python with "
        "`nflreadpy`), 2018-2024 regular seasons. Each row is one play. We "
        "use the situation (down, distance, field position, score "
        "differential, time remaining, timeouts), shotgun and no-huddle "
        "flags, and nflfastR's win probability and win probability added.")

    st.header("Key Characteristics")
    c1, c2, c3 = st.columns(3)
    c1.metric("Run/pass plays", f"{m['n_train'] + m['n_test']:,}")
    c2.metric("Fourth-down plays", f"{m['n_fourth']:,}")
    c3.metric("Seasons", "2018-2024")

    st.header("Approach")
    st.write(
        "**Run/pass:** logistic regression trained on 2018-2023 and tested on "
        "the unseen 2024 season, compared with an 'always guess pass' "
        "baseline. **Fourth down:** a gradient-boosting model estimates the "
        "win probability added by each option (go, punt, field goal) in "
        "every situation. We compare the highest-rated option to the "
        "coach's actual choice.")

    st.header("Limitations")
    st.write(
        "- Only 2018-2024 NFL regular seasons, so results do not generalize "
        "to college or earlier eras.\n"
        "- Formation data is not available for all seasons, so we use "
        "shotgun and no-huddle flags.\n"
        "- The run/pass model predicts what teams *do*, not what they "
        "*should* do.\n"
        "- The win-probability model is a simplification: it cannot see "
        "injuries, matchups, or in-game context, and it is trained on "
        "decisions coaches actually made, so estimates for rarely chosen "
        "options are less reliable.")

    st.header("Ethical Considerations")
    st.write(
        "The data is public game information with no private personal data. "
        "Models learn past behavior and reproduce coaches' tendencies. Team "
        "gaps are shown as patterns, not claims that a specific coach is "
        "wrong. Data comes from nflverse and is used under its licensing "
        "terms.")

# ------------------------------------------------------- Run/Pass Predictor
with tab_runpass:
    st.header("Run/Pass Predictor")
    st.write(f"On unseen 2024 plays, the model is right "
             f"**{m['model_accuracy']:.1%}** of the time vs. "
             f"**{m['baseline_accuracy']:.1%}** for always guessing pass.")

    left, right = st.columns(2)
    with left:
        down = st.selectbox("Down", [1, 2, 3, 4], index=1)
        ydstogo = st.slider("Yards to go", 1, 25, 7)
        yardline = st.slider("Yards from opponent end zone", 1, 99, 60)
        score_diff = st.slider("Score differential (offense minus defense)",
                               -28, 28, 0)
    with right:
        qtr = st.selectbox("Quarter", [1, 2, 3, 4], index=0)
        minutes = st.slider("Minutes left in quarter", 0, 15, 8)
        timeouts = st.selectbox("Offense timeouts remaining",
                                [0, 1, 2, 3], index=3)
        shotgun = st.checkbox("Shotgun formation")
        no_huddle = st.checkbox("No huddle")

    situation = pd.DataFrame([{
        "ydstogo": ydstogo, "yardline_100": yardline,
        "score_differential": score_diff,
        "game_seconds_remaining": (4 - qtr) * 900 + minutes * 60,
        "posteam_timeouts_remaining": timeouts,
        "shotgun": int(shotgun), "no_huddle": int(no_huddle),
        "down": down, "qtr": qtr}])
    p_pass = load_model().predict_proba(situation)[0][1]
    st.subheader(f"Predicted pass probability: {p_pass:.0%}")
    st.progress(float(p_pass))

    st.subheader("Pass rate by down and distance")
    fig = px.imshow(heat, text_auto=".0%", color_continuous_scale="Blues",
                    labels=dict(x="Yards to go", y="Down", color="Pass rate"))
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("What drives play calling (model coefficients)")
    fig = px.bar(coefs, x="coefficient", y="feature", orientation="h")
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Positive = more likely pass; negative = more likely run. "
               "Numeric features are standardized.")

# --------------------------------------------------------- 4th-Down Explorer
with tab_fourth:
    st.header("4th-Down Explorer")
    seasons = st.slider("Seasons", 2018, 2024, (2018, 2024))
    view = fourth[fourth["season"].between(*seasons)]

    a, b, c = st.columns(3)
    a.metric("Coach matched model's best option", f"{view['match'].mean():.1%}")
    b.metric("Clear misses (2+ pt WP gap)", f"{view['clear_miss'].mean():.1%}")
    c.metric("Go-for-it rate", f"{(view['decision'] == 'go').mean():.1%}")

    trend = (fourth.assign(go=fourth["decision"] == "go")
             .groupby("season")["go"].mean().reset_index())
    fig = px.line(trend, x="season", y="go", markers=True,
                  title="How often teams go for it on 4th down")
    fig.update_yaxes(tickformat=".0%", title="Go-for-it rate")
    st.plotly_chart(fig, use_container_width=True)

    by_dist = (view.groupby("distance_bucket", observed=True)["match"]
               .apply(lambda s: 1 - s.mean()).reset_index())
    fig = px.bar(by_dist, x="distance_bucket", y="match",
                 title="Where coaches and the model disagree, by yards to go")
    fig.update_yaxes(tickformat=".0%", title="Disagreement rate")
    fig.update_xaxes(title="Yards to go")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Explore a situation")
    ytg = st.slider("Yards to go range", 1, 20, (1, 20))
    table = view[view["ydstogo"].between(*ytg)]
    st.dataframe(table[["season", "posteam", "ydstogo", "yardline_100",
                        "score_differential", "decision", "best_decision",
                        "wp_gap"]].head(500), use_container_width=True)

# ---------------------------------------------------------- Team Comparison
with tab_teams:
    st.header("Team Comparison")
    metric = st.selectbox("Metric",
                          ["match_rate", "go_rate", "clear_miss_rate"])
    picked = st.multiselect("Teams (leave empty for all)",
                            sorted(teams["posteam"].unique()))
    data = teams[teams["posteam"].isin(picked)] if picked else teams
    fig = px.bar(data.sort_values(metric), x=metric, y="posteam",
                 orientation="h", height=700)
    fig.update_xaxes(tickformat=".0%")
    st.plotly_chart(fig, use_container_width=True)
    st.caption("These are patterns, not claims that a specific coach is "
               "wrong: the model cannot see injuries, matchups, or game "
               "context.")

# ------------------------------------------------------------- Key Insights
with tab_insights:
    st.header("Key Insights")
    st.markdown(f"""
- **Game situation alone predicts run vs. pass {m['model_accuracy']:.1%} of the
  time** on unseen 2024 plays, vs. {m['baseline_accuracy']:.1%} for always
  guessing pass. When the model predicts a pass it is right
  {m['precision_pass']:.1%} of the time and catches {m['recall_pass']:.1%} of
  all passes.
- **Third-and-medium/long is almost always a pass; first-and-short leans
  run.** See the heatmap in the Run/Pass Predictor tab.
- **Coaches chose the model's top-rated option on {m['match_rate']:.1%} of
  fourth downs**, with clear misses (2+ points of win probability) on
  {m['clear_miss_rate']:.1%}.
- The overall go-for-it rate was {m['go_rate_overall']:.1%}; see the trend
  chart in the 4th-Down Explorer.
- Coaches try to be unpredictable, so no situational model will be perfect.
""")
