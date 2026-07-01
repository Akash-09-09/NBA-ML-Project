import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import os

def main():
    print("Step 1: Loading cleaned dataset...")
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(script_dir, "cleaned_seasons.csv")
    
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Could not find cleaned_seasons.csv at {data_path}. Please run clean_data.py first!")
        
    df = pd.read_csv(data_path)
    print(f"Loaded {df.shape[0]} rows and {df.shape[1]} columns.")

    print("\nStep 2: Defining features and target...")
    features = [
        'age', 
        'player_height', 
        'player_weight', 
        'gp', 
        'reb', 
        'ast', 
        'usg_pct', 
        'ts_pct', 
        'team_abbreviation', 
        'country'
    ]
    target = 'pts'
    
    X = df[features]
    y = df[target]

    print("\nStep 3: Splitting data into Train and Test sets (80% / 20%)...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"Training set: {X_train.shape[0]} rows")
    print(f"Test set: {X_test.shape[0]} rows")

    print("\nStep 4: Creating the Preprocessing Pipeline...")
    categorical_features = ['team_abbreviation', 'country']
    
    # We use ColumnTransformer to encode team and country dynamically
    preprocessor = ColumnTransformer(
        transformers=[
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_features)
        ],
        remainder='passthrough'
    )

    print("\nStep 5: Training and Evaluating Models...")
    
    # Model A: Linear Regression
    print("-> Training Linear Regression...")
    lr_pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('regressor', LinearRegression())
    ])
    lr_pipeline.fit(X_train, y_train)
    lr_preds = lr_pipeline.predict(X_test)
    
    lr_mae = mean_absolute_error(y_test, lr_preds)
    lr_rmse = np.sqrt(mean_squared_error(y_test, lr_preds))
    lr_r2 = r2_score(y_test, lr_preds)

    # Model B: Random Forest Regressor
    print("-> Training Random Forest Regressor...")
    rf_pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('regressor', RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1))
    ])
    rf_pipeline.fit(X_train, y_train)
    rf_preds = rf_pipeline.predict(X_test)
    
    rf_mae = mean_absolute_error(y_test, rf_preds)
    rf_rmse = np.sqrt(mean_squared_error(y_test, rf_preds))
    rf_r2 = r2_score(y_test, rf_preds)

    print("\n==================================================")
    print("        MODEL COMPARISON SUMMARY")
    print("==================================================")
    print(f"{'Metric':<30} | {'Linear Regression':<20} | {'Random Forest':<20}")
    print("-" * 76)
    print(f"{'Mean Absolute Error (MAE)':<30} | {lr_mae:<20.4f} | {rf_mae:<20.4f}")
    print(f"{'Root Mean Squared Error (RMSE)':<30} | {lr_rmse:<20.4f} | {rf_rmse:<20.4f}")
    print(f"{'R^2 Score (Variance)':<30} | {lr_r2*100:<19.2f}% | {rf_r2*100:<19.2f}%")
    print("==================================================")

    # Automated Model Selection
    print("\nStep 6: Saving the best model pipeline...")
    best_model = None
    best_name = ""
    
    if rf_r2 > lr_r2:
        best_model = rf_pipeline
        best_name = "Random Forest Regressor"
    else:
        best_model = lr_pipeline
        best_name = "Linear Regression"
        
    print(f"Selecting {best_name} as the best model (Higher R^2 score).")
    
    model_save_path = os.path.join(script_dir, "nba_pipeline.pkl")
    joblib.dump(best_model, model_save_path)
    print(f"Best pipeline saved successfully to: {model_save_path}")

if __name__ == "__main__":
    main()
