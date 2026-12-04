# NFL Decision Making: Streamlit App
DS 201 Final Project by Daniel Adefolarin and Gavin Ananian

Live app: PASTE_STREAMLIT_URL_HERE
Analysis code and data: https://github.com/ananiang/NFL-Decision-Analysis

## Repository structure
| File | Description |
|---|---|
| `app.py` | The Streamlit app (all five tabs) |
| `requirements.txt` | Python packages the app needs |
| `fourth_down_results.csv.gz` | Play-level fourth-down results from the 4th-down model |
| `team_summary.csv` | Team-level go-for-it and agreement rates |
| `pass_rate_heatmap.csv` | Pass rate by down and distance |
| `runpass_coefficients.csv` | Run/pass model coefficients |
| `runpass_model.joblib` | Trained run/pass logistic regression model |
| `metrics.json` | Model accuracy and summary numbers shown in the app |

The data files were produced by the notebooks in the analysis repository.

## Key app features
- **Overview:** problem statement, data source, key characteristics, approach, limitations, ethical considerations
- **Run/Pass Predictor:** set a game situation with sliders and get a predicted pass probability, plus a pass-rate heatmap and model coefficients
- **4th-Down Explorer:** filter by season, see how often coaches chose the model's top option, the go-for-it trend, and a table of individual plays
- **Team Comparison:** compare teams on go-for-it rate, agreement rate, and clear-miss rate
- **Key Insights:** written summary of results

## Run locally
    pip install -r requirements.txt
    streamlit run app.py
