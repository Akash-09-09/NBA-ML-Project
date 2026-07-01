# NBA Player Points Predictor

## Project Description
A professional machine learning project that predicts an NBA player's average points per game (`pts`) based on physical attributes, team/country context, and key basketball stats (Rebounds, Assists, Usage Rate, and True Shooting Percentage).

Instead of manual preprocessing hacks, it uses an end-to-end **scikit-learn Pipeline** incorporating dynamic one-hot encoding (`ColumnTransformer`) and a `RandomForestRegressor`.

## Core Project Files
- `train.py`: Data loading, pipeline construction, training, evaluation, and saving.
- `app.py`: Streamlit-based interactive web application.
- `all_seasons.csv`: Historical dataset of NBA player seasons (1996-2022).
- `requirements.txt`: Package dependencies.

## Model Features
1. **Demographics:** `age`, `player_height`, `player_weight`, `country`
2. **Context:** `team_abbreviation`, `gp` (Games Played)
3. **Basketball Performance:** `reb` (Rebounds), `ast` (Assists), `usg_pct` (Usage Rate), `ts_pct` (True Shooting %)

## How to Run

1. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Train the Model:**
   ```bash
   python train.py
   ```
   This will train the pipeline on the historical data, output performance metrics (MAE, R²), and save the model file `nba_pipeline.pkl` locally (which is excluded from Git to prevent large files in the repository).

3. **Launch the Web App:**
   ```bash
   streamlit run app.py
   ```
