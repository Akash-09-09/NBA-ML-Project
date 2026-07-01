import streamlit as st
import pandas as pd
import joblib
import os

# -----------------------------
# PAGE CONFIGURATION & STYLING
# -----------------------------
st.set_page_config(
    page_title="NBA Player Points Predictor",
    page_icon="🏀",
    layout="centered"
)

# Custom premium styling using CSS
st.markdown("""
<style>
    /* Gradient Title */
    .title-gradient {
        background: linear-gradient(90deg, #f97316, #facc15);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.8rem;
        font-weight: 800;
        text-align: center;
        margin-bottom: 5px;
    }
    .subtitle {
        text-align: center;
        color: #94a3b8;
        font-size: 1.1rem;
        margin-bottom: 30px;
    }
    /* Section headers */
    .section-title {
        color: #f97316;
        font-size: 1.3rem;
        font-weight: 700;
        margin-top: 15px;
        margin-bottom: 15px;
        border-left: 4px solid #f97316;
        padding-left: 8px;
    }
    /* Prediction output card */
    .result-card {
        background: linear-gradient(135deg, rgba(249, 115, 22, 0.15) 0%, rgba(30, 41, 59, 0.8) 100%);
        border: 2px solid #f97316;
        border-radius: 16px;
        padding: 25px;
        text-align: center;
        margin-top: 25px;
        box-shadow: 0 10px 25px -5px rgba(249, 115, 22, 0.2);
    }
    .result-score {
        font-size: 4.5rem;
        font-weight: 900;
        color: #f97316;
        text-shadow: 0 0 15px rgba(249, 115, 22, 0.5);
        margin: 5px 0;
    }
</style>
""", unsafe_allow_html=True)

# -----------------------------
# LOAD PIPELINE & UNIQUE CATEGORIES
# -----------------------------
script_dir = os.path.dirname(os.path.abspath(__file__))
pipeline_path = os.path.join(script_dir, "nba_pipeline.pkl")
data_path = os.path.join(script_dir, "cleaned_seasons.csv")

@st.cache_resource
def load_model_pipeline():
    if not os.path.exists(pipeline_path):
        st.error(f"Trained model pipeline not found at {pipeline_path}. Please run train.py first!")
        st.stop()
    return joblib.load(pipeline_path)

@st.cache_data
def get_unique_categories():
    if not os.path.exists(data_path):
        st.error(f"Dataset not found at {data_path}.")
        st.stop()
    df = pd.read_csv(data_path)
    teams = sorted(df['team_abbreviation'].dropna().unique())
    countries = sorted(df['country'].dropna().unique())
    return teams, countries

# Load resources
pipeline = load_model_pipeline()
teams, countries = get_unique_categories()

# -----------------------------
# APP HEADER
# -----------------------------
st.markdown('<div class="title-gradient">🏀 NBA Points Predictor</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Predict a player\'s points per game using a professional ML pipeline</div>', unsafe_allow_html=True)

# -----------------------------
# USER INPUTS
# -----------------------------
col1, col2 = st.columns(2)

with col1:
    st.markdown('<div class="section-title">👤 Player Profile</div>', unsafe_allow_html=True)
    age = st.slider("Age", 18, 45, 25, help="Player's age during the season")
    height = st.slider("Height (cm)", 150, 230, 200, help="Player's height in centimeters")
    weight = st.slider("Weight (kg)", 60, 150, 95, help="Player's weight in kilograms")
    country = st.selectbox("Country of Origin", countries, index=countries.index("USA") if "USA" in countries else 0)

with col2:
    st.markdown('<div class="section-title">📊 Context & Team</div>', unsafe_allow_html=True)
    team = st.selectbox("Team abbreviation", teams, index=teams.index("LAL") if "LAL" in teams else 0)
    gp = st.slider("Games Played (GP)", 1, 82, 60, help="Number of games played in the season (Max 82)")
    reb = st.slider("Rebounds per Game (RPG)", 0.0, 20.0, 4.0, step=0.1, help="Average rebounds per game")
    ast = st.slider("Assists per Game (APG)", 0.0, 15.0, 3.0, step=0.1, help="Average assists per game")

st.markdown('<div class="section-title">⚡ Advanced Metrics</div>', unsafe_allow_html=True)
col3, col4 = st.columns(2)

with col3:
    usg_pct_input = st.slider(
        "Usage Rate (USG%)", 
        5.0, 50.0, 20.0, 
        step=0.5, 
        help="Percentage of team plays finished by the player. Superstars are >25%, role players 15-20%."
    )

with col4:
    ts_pct_input = st.slider(
        "True Shooting % (TS%)", 
        30.0, 80.0, 55.0, 
        step=0.5, 
        help="Shooting efficiency accounting for 2P, 3P, and FT. League average is around 55%. Elite is >60%."
    )

# -----------------------------
# PREDICTION LOGIC
# -----------------------------
# Convert percentages back to decimals as expected by the model
usg_pct = usg_pct_input / 100.0
ts_pct = ts_pct_input / 100.0

# Prepare input DataFrame with exact columns expected by pipeline
input_df = pd.DataFrame([{
    'age': age,
    'player_height': height,
    'player_weight': weight,
    'gp': gp,
    'reb': reb,
    'ast': ast,
    'usg_pct': usg_pct,
    'ts_pct': ts_pct,
    'team_abbreviation': team,
    'country': country
}])

if st.button("🔮 Predict Points Per Game", use_container_width=True):
    # The pipeline handles One-Hot Encoding and prediction internally!
    prediction = pipeline.predict(input_df)[0]
    
    # Cap predictions at a minimum of 0.0 just in case
    prediction = max(0.0, prediction)
    
    st.markdown(f"""
    <div class="result-card">
        <div style="font-size: 1.1rem; color: #cbd5e1; font-weight: 600; letter-spacing: 1px;">PREDICTED POINTS PER GAME</div>
        <div class="result-score">{prediction:.1f}</div>
        <div style="color: #cbd5e1; font-size: 0.95rem; margin-top: 10px;">
            Predicted average points scored per game by a player with these attributes.
        </div>
    </div>
    """, unsafe_allow_html=True)