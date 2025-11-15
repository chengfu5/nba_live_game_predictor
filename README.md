# Live NBA Scoreboard and Win Probability Dashboard

This project is a live web application that predicts the win probability of live NBA games as they happen. It uses the best performing machine learning model (XGBoost) trained on historical play-by-play data from the 2022-23 season to generate predictions, which are then displayed on an interactive dashboard built with Plotly and Dash.

## Core Features

* Live Win Probabilty: The model calculates the win probability after every play.
* Real-Time Data: Fetches live play-by-play, box score, and game status data directly from NBA data feeds.
* Interactive Charts
    * Win Probability Trend
    * Score Progression
* Live Play-By-Play of 10 most recent plays
* Live Box Score of key staistics for each player
* Game Selection Tab
    * Features a scrollable tab for game selection with current team records and game time
* Edge Case Handling:
    * Overtime: Counts all overtime periods the "same" for the purposes of predictions and applies a "confidence penalty" to prevent volatile periods due to lack of training data for extra overtime periods.
    * Blowouts: Caps probability at 99.9% in-game to maintain realistic nature

## Project Pipeline

The project was executed in two phases: model training and tuning (offline) and live predictions (real-time).

1. Historical Data Collection: Used the script `collect_data.py` and the `nba-api` library
2. Feature Engineering: Raw data processed to create predictive features like `SCORE_MARGIN_SQ` and `SECONDS_REMAINING_SQ` in addition to standard features.
3. Model Training: Three initial models were used and compared for performance, but the XGBoost model with hyperparameter tuning was used as the final selected model in `train_model_xgboost.py`. The final model was saved using `.joblib` in `nba_win_predictor+xgb.joblib`.
4. Live Dashboard: This is the primary front-end focus of the project which is featured in `live_predictor_plotly.py`.

## Technology Stack

* Python
* Dashboard: Plotly and Dash
* Machine Learning: XGBoost, Random Forest, Scikit-learn, Pandas
* Data Fetching: `nba-api`
* Pipeline Storage: `.joblib`

## Deployment to Render

1. Create a `Procfile.txt`:
```bash
web: gunicorn live_predictor_plotly:server
```

2. Create a `requirements.txt`

3. Push to GitHub with all necessary files in directory

4. Deploy on Render:

* Set Build Command to:
```bash
pip install -r requirements.txt
```

* Set Start Command to:
```bash
gunicorn live_predictor_plotly:server
```

* Render will automatically deploy the application with a public URL.

Find the live deployed version of this project at: https://nba-live-scoreboard-1dq4.onrender.com/ 