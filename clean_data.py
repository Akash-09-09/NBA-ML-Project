import pandas as pd
import numpy as np
import io

def eda_and_clean():
    print("==================================================")
    print("   STEP 1: EXPLORATORY DATA ANALYSIS (EDA)")
    print("==================================================")
    
    # 1. Load data
    df = pd.read_csv("all_seasons.csv")
    
    # Clean up index column if it exists
    if 'Unnamed: 0' in df.columns:
        df = df.drop(columns=['Unnamed: 0'])
        
    # 2. Inspect shape
    shape = df.shape
    print(f"\n[1] Dataset Shape:")
    print(f"Total Rows: {shape[0]}, Total Columns: {shape[1]}")
    
    # 3. View Head and Tail
    print(f"\n[2] First 3 rows (Head):")
    print(df.head(3).to_string())
    
    print(f"\n[3] Last 3 rows (Tail):")
    print(df.tail(3).to_string())
    
    # 4. Dataset Info (Non-null counts and Data types)
    print(f"\n[4] Dataset Info (Column Types & Non-Null Counts):")
    buf = io.StringIO()
    df.info(buf=buf)
    print(buf.getvalue())
    
    # 5. Descriptive Statistics
    print(f"\n[5] Descriptive Statistics (Numerical Columns):")
    print(df.describe().to_string())
    
    print("\n==================================================")
    print("   STEP 2: DATA CLEANING & QUALITY CHECK")
    print("==================================================")
    
    # 1. Check duplicates
    duplicate_count = df.duplicated().sum()
    print(f"\n[1] Duplicate Rows:")
    print(f"Number of duplicate rows found: {duplicate_count}")
    if duplicate_count > 0:
        df = df.drop_duplicates()
        print("Dropped duplicate rows.")
        
    # 2. Check for missing (null) values and calculate percentages
    null_counts = df.isnull().sum()
    null_percentages = (df.isnull().sum() / len(df)) * 100
    missing_data = pd.DataFrame({
        'Missing Values': null_counts,
        'Percentage (%)': null_percentages
    })
    
    print(f"\n[2] Missing Data Summary:")
    print(missing_data[missing_data['Missing Values'] > 0].to_string())
    if missing_data['Missing Values'].sum() == 0:
        print("No missing (null) values found in the dataset!")
        
    # 3. Handling Null values (Just in case)
    # Let's write a robust cleaning logic. If any null values exist in our target or features, 
    # we will handle them.
    # Target: 'pts'
    # Features: 'age', 'player_height', 'player_weight', 'gp', 'reb', 'ast', 'usg_pct', 'ts_pct', 'team_abbreviation', 'country'
    features_to_check = ['pts', 'age', 'player_height', 'player_weight', 'gp', 'reb', 'ast', 'usg_pct', 'ts_pct', 'team_abbreviation', 'country']
    
    initial_len = len(df)
    
    # Drop rows where the target or features are null (since this is clean historical NBA data, nulls should be very rare or non-existent)
    df = df.dropna(subset=features_to_check)
    dropped_rows = initial_len - len(df)
    
    if dropped_rows > 0:
        print(f"\n[3] Handled Null Values:")
        print(f"Dropped {dropped_rows} rows containing missing values in features or target columns.")
    else:
        print(f"\n[3] Handled Null Values:")
        print("No action needed: all critical features and target values are fully populated.")
        
    # 4. Save the finalized clean data
    df.to_csv("cleaned_seasons.csv", index=False)
    print(f"\nCleaned dataset successfully saved to: cleaned_seasons.csv (Shape: {df.shape})")

if __name__ == "__main__":
    eda_and_clean()
