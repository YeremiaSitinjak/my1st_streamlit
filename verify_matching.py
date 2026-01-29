
import pandas as pd
import numpy as np
import time
from sklearn.neighbors import NearestNeighbors
from datetime import datetime, time as datetime_time

# --- PREPROCESSING (From app.py) ---
def convert_clock_orientation(val):
    try:
        if isinstance(val, str):
            val = val.strip()
            if ":" in val:
                hours, minutes = map(int, val.split(":"))
                return (hours % 12) * 30 + (minutes / 60) * 30
        elif isinstance(val, (pd.Timestamp, datetime_time)):
            return (val.hour % 12) * 30 + (val.minute / 60) * 30
        elif isinstance(val, (int, float)):
            return val
        return np.nan
    except Exception as e:
        return np.nan

def preprocess_data(df):
    df.columns = df.columns.str.strip().str.lower()
    
    # Mapping for column names if they differ
    column_mapping = {
        "anomaly type / component type": "component/anomaly type",
        "o'clock orientation": "clock orientation"
    }
    df.rename(columns=column_mapping, inplace=True)
    
    required_columns = ["log distance [m]", "component/anomaly type", "clock orientation"]
    for col in required_columns:
        if col not in df.columns:
            df[col] = np.nan
            
    # Ensure numeric types are strictly enforced
    cols_to_numeric = ["width [mm]", "length [mm]", "depth [%]", "log distance [m]"]
    for col in cols_to_numeric:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            
    df["clock orientation"] = df["clock orientation"].apply(convert_clock_orientation)
    df["clock orientation"] = pd.to_numeric(df["clock orientation"], errors="coerce")
    
    df["component/anomaly type"] = df["component/anomaly type"].astype(str)
    
    # Drop rows where essential matching data is missing
    df = df.dropna(subset=["log distance [m]", "clock orientation", "width [mm]", "length [mm]"])
    
    return df

# --- OLD LOGIC (Simulated) ---
def old_rule_based_defect_matching(historical_data, defect_tol_pct, pos_tol):
    matched_rows = []
    unmatched_rows = []
    years = sorted(historical_data.keys())
    for i, year in enumerate(years[:-1]):
        df1 = historical_data[year]
        df2 = historical_data[years[i+1]]
        anomalies1 = df1[df1["component/anomaly type"].str.contains("anomaly", case=False, na=False)].copy()
        anomalies2 = df2[df2["component/anomaly type"].str.contains("anomaly", case=False, na=False)].copy()

        for idx1, row1 in anomalies1.iterrows():
            width_tol = row1["width [mm]"] * defect_tol_pct
            length_tol = row1["length [mm]"] * defect_tol_pct
            matches = anomalies2[
                (abs(anomalies2["width [mm]"] - row1["width [mm]"]) <= width_tol) &
                (abs(anomalies2["length [mm]"] - row1["length [mm]"]) <= length_tol) &
                (abs(anomalies2["log distance [m]"] - row1["log distance [m]"]) <= pos_tol) &
                (abs(anomalies2["clock orientation"] - row1["clock orientation"]) <= pos_tol)
            ]
            if not matches.empty:
                for idx2, row2 in matches.iterrows():
                    matched_rows.append({
                        "Year1": year, "Index1": idx1, "Distance1": row1["log distance [m]"], "Orientation1": row1["clock orientation"],
                        "Width1": row1["width [mm]"], "Length1": row1["length [mm]"],"Depth1": row1.get("depth [%]", np.nan),
                        "Year2": years[i+1], "Index2": idx2, "Distance2": row2["log distance [m]"], "Orientation2": row2["clock orientation"],
                        "Width2": row2["width [mm]"], "Length2": row2["length [mm]"],"Depth2": row2.get("depth [%]", np.nan)
                    })
            else:
                unmatched_rows.append({
                    "Year": year, "Index": idx1, "Distance": row1["log distance [m]"], "Orientation": row1["clock orientation"],
                    "Width": row1["width [mm]"], "Length": row1["length [mm]"],"Depth": row1.get("depth [%]", np.nan)
                })

    matched_df = pd.DataFrame(matched_rows)
    unmatched_df = pd.DataFrame(unmatched_rows)
    return matched_df, unmatched_df

# --- NEW LOGIC (As implemented in app.py) ---
def new_rule_based_defect_matching(historical_data, defect_tol_pct, pos_tol):
    matched_rows = []
    unmatched_rows = []
    years = sorted(historical_data.keys())

    for i, year in enumerate(years[:-1]):
        df1 = historical_data[year]
        df2 = historical_data[years[i+1]]
        
        anomalies1 = df1[df1["component/anomaly type"].str.contains("anomaly", case=False, na=False)].copy()
        anomalies2 = df2[df2["component/anomaly type"].str.contains("anomaly", case=False, na=False)].copy()
        
        if anomalies1.empty:
            continue
            
        if anomalies2.empty:
            for idx1, row1 in anomalies1.iterrows():
                unmatched_rows.append({
                    "Year": year, "Index": idx1, "Distance": row1["log distance [m]"], "Orientation": row1["clock orientation"],
                    "Width": row1["width [mm]"], "Length": row1["length [mm]"],"Depth": row1.get("depth [%]", np.nan)
                })
            continue

        X1 = anomalies1[["log distance [m]", "clock orientation"]].values
        X2 = anomalies2[["log distance [m]", "clock orientation"]].values

        nn = NearestNeighbors(radius=pos_tol, metric='chebyshev')
        nn.fit(X2)
        _, neighbor_indices = nn.radius_neighbors(X1)

        for j, (idx1, row1) in enumerate(anomalies1.iterrows()):
            candidates_idx = neighbor_indices[j]
            matched = False
            
            if len(candidates_idx) > 0:
                width_tol = row1["width [mm]"] * defect_tol_pct
                length_tol = row1["length [mm]"] * defect_tol_pct
                
                candidates = anomalies2.iloc[candidates_idx]
                
                valid_matches = candidates[
                    (abs(candidates["width [mm]"] - row1["width [mm]"]) <= width_tol) &
                    (abs(candidates["length [mm]"] - row1["length [mm]"]) <= length_tol)
                ]
                
                if not valid_matches.empty:
                    matched = True
                    for idx2, row2 in valid_matches.iterrows():
                        matched_rows.append({
                            "Year1": year, "Index1": idx1, "Distance1": row1["log distance [m]"], "Orientation1": row1["clock orientation"],
                            "Width1": row1["width [mm]"], "Length1": row1["length [mm]"], "Depth1": row1.get("depth [%]", np.nan),
                            "Year2": years[i+1], "Index2": idx2, "Distance2": row2["log distance [m]"], "Orientation2": row2["clock orientation"],
                            "Width2": row2["width [mm]"], "Length2": row2["length [mm]"], "Depth2": row2.get("depth [%]", np.nan)
                        })

            if not matched:
                unmatched_rows.append({
                    "Year": year, "Index": idx1, "Distance": row1["log distance [m]"], "Orientation": row1["clock orientation"],
                    "Width": row1["width [mm]"], "Length": row1["length [mm]"], "Depth": row1.get("depth [%]", np.nan)
                })

    matched_df = pd.DataFrame(matched_rows)
    unmatched_df = pd.DataFrame(unmatched_rows)
    
    if matched_df.empty: matched_df = pd.DataFrame() 
    if unmatched_df.empty: unmatched_df = pd.DataFrame()

    return matched_df, unmatched_df

# --- RUNNER ---
if __name__ == "__main__":
    file_path1 = "YKN OGOL 2014_format app_small.xlsx"
    file_path2 = "YKN OGOL 2018_format app_small.xlsx"
    
    print(f"Loading files: {file_path1}, {file_path2}...")
    try:
        # Check if files exist to avoid confusion
        import os
        if not os.path.exists(file_path1): print(f"MISSING: {file_path1}")
        if not os.path.exists(file_path2): print(f"MISSING: {file_path2}")
        
        df_2014 = pd.read_excel(file_path1)
        df_2018 = pd.read_excel(file_path2)
        
        print("Preprocessing data...")
        df_2014 = preprocess_data(df_2014)
        df_2018 = preprocess_data(df_2018)
        
        print(f"2014 rows (cleaned): {len(df_2014)}")
        print(f"2018 rows (cleaned): {len(df_2018)}")
        
        historical_data = {
            "2014": df_2014,
            "2018": df_2018
        }
        
        defect_tol_pct = 0.05 # 5% default in app
        pos_tol = 5.0 # 5.0 default in app? need to check
        
        print("\n--- Running OLD Implementation (Small Real Data) ---")
        start_old = time.time()
        matched_old, unmatched_old = old_rule_based_defect_matching(historical_data, defect_tol_pct, pos_tol)
        end_old = time.time()
        time_old = end_old - start_old
        print(f"Old Time: {time_old:.4f} seconds")
        print(f"Matched: {len(matched_old)}, Unmatched: {len(unmatched_old)}")

        print("\n--- Running NEW Implementation (Small Real Data) ---")
        start_new = time.time()
        matched_new, unmatched_new = new_rule_based_defect_matching(historical_data, defect_tol_pct, pos_tol)
        end_new = time.time()
        time_new = end_new - start_new
        print(f"New Time: {time_new:.4f} seconds")
        print(f"Matched: {len(matched_new)}, Unmatched: {len(unmatched_new)}")
        
        speedup = time_old / time_new if time_new > 0 else 0
        print(f"\nSpeedup: {speedup:.2f}x")
        
        # Verification
        if len(matched_old) == len(matched_new):
            print("MATCH COUNT: PASS")
        else:
            print("MATCH COUNT: FAIL")
            
        if len(unmatched_old) == len(unmatched_new):
            print("UNMATCH COUNT: PASS")
        else:
            print("UNMATCH COUNT: FAIL")
            
    except FileNotFoundError:
        print("Error: Files not found. Please ensure the Excel files are in the directory.")
    except Exception as e:
        import traceback
        traceback.print_exc()

