import streamlit as st
import pandas as pd
import numpy as np
import io
import json
from datetime import datetime, time
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.ensemble import IsolationForest, RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from scipy import stats
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection
import matplotlib.patches as patches
from sklearn.model_selection import train_test_split,RandomizedSearchCV
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GridSearchCV

# Initialize session state for segmented analysis
if 'segmented_results' not in st.session_state:
    st.session_state.segmented_results = None
if 'segment_stats' not in st.session_state:
    st.session_state.segment_stats = None
if 'segments' not in st.session_state:
    st.session_state.segments = None
if 'historical_data' not in st.session_state:
    st.session_state.historical_data = None
if 'unmatched_welds' not in st.session_state:
    st.session_state.unmatched_welds = None
if 'defect_matching_results' not in st.session_state:
    st.session_state.defect_matching_results = None
if 'defect_matching_plot' not in st.session_state:
    st.session_state.defect_matching_plot = None
if "run_global_isolation" not in st.session_state:
    st.session_state.run_global_isolation = False


# Set page configuration
st.set_page_config(layout="wide", page_title="P-ILI ML App", page_icon="🤖")

def inject_custom_styles():
    import base64

    # Encode the background image
    with open("bg.jpg", "rb") as img:
        encoded = base64.b64encode(img.read()).decode()

    st.markdown(
        f"""
        <style>
        /* === Static Background Image === */
        html, body, [data-testid="stAppViewContainer"], [data-testid="stApp"] {{
            height: 100%;
            background: url("data:image/jpeg;base64,{encoded}") no-repeat center center fixed;
            background-size: cover;
        }}

        /* Optional: light overlay to enhance text readability */
        [data-testid="stAppViewContainer"]::before {{
            content: "";
            position: fixed;
            top: 0; left: 0; right: 0; bottom: 0;
            background: rgba(255, 255, 255, 0.15);  /* adjust 0.15–0.3 for brightness */
            z-index: -1;
        }}

        /* === App Container Styling === */
        .stApp {{
            background-color: rgba(255, 255, 255, 0.88) !important;
            border-radius: 12px;
            padding: 1rem;
        }}

        /* === Top Header Styling === */
        [data-testid="stHeader"] {{
            background-color: rgba(255, 255, 255, 0.6);
            backdrop-filter: blur(6px);
        }}
        [data-testid="stHeader"] * {{
            color: #111 !important;
        }}

        /* === Sidebar Styling === */
        section[data-testid="stSidebar"] {{
            background: rgba(255, 255, 255, 0.92);
            padding: 1.5rem 1rem;
            border-radius: 16px;
            box-shadow: 0 8px 20px rgba(0, 0, 0, 0.12);
            margin: 20px;
        }}
        section[data-testid="stSidebar"] .block-container {{
            padding-top: 0rem;
            padding-bottom: 0rem;
        }}

        /* === Scrollbar Styling === */
        ::-webkit-scrollbar {{
            width: 6px;
        }}
        ::-webkit-scrollbar-thumb {{
            background-color: #ccc;
            border-radius: 10px;
        }}
        ::-webkit-scrollbar-thumb:hover {{
            background: #999;
        }}

        /* === Button Hover === */
        button[kind="primary"] {{
            transition: 0.3s ease all;
        }}
        button[kind="primary"]:hover {{
            transform: scale(1.03);
            background-color: #4a90e2 !important;
        }}

        /* === Header Font Styling === */
        h1, h2, h3 {{
            font-family: 'Segoe UI', sans-serif;
            font-weight: 600;
            letter-spacing: -0.5px;
        }}

        /* === Main Content Elevation === */
        section.main > div {{
            background-color: rgba(255,255,255,0.94);
            border-radius: 12px;
            padding: 20px;
            box-shadow: 0 4px 14px rgba(0,0,0,0.06);
        }}

        /* === Expander Styling === */
        div[data-testid="stExpander"] {{
            background-color: #ffffff !important;  /* solid white body */
            border-radius: 12px !important;
            box-shadow: 0 2px 10px rgba(0,0,0,0.08);
            margin-bottom: 1rem !important;
        }}

        /* Expander header (summary section) */
        div[data-testid="stExpander"] summary {{
            background-color: #f9f9f9 !important;  /* light header */
            border-radius: 12px 12px 0 0 !important;
            font-weight: 600 !important;
            color: #222 !important;
            padding: 0.6rem 1rem !important;
        }}

        /* Expander content area */
        div[data-testid="stExpander"] > div:nth-child(2) {{
            background-color: #ffffff !important;
            border-radius: 0 0 12px 12px !important;
            padding: 1rem !important;
            color: #111 !important;
        }}

        /* Hover effect */
        div[data-testid="stExpander"]:hover {{
            box-shadow: 0 4px 12px rgba(0,0,0,0.12);
            transition: 0.25s ease-in-out;
        }}
        
        </style>
        """,
        unsafe_allow_html=True
    )


inject_custom_styles()


# Apply caching to data preprocessing for better performance
@st.cache_data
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
    # Adding log distance and clock orientation to this list
    numeric_cols = ["width [mm]", "length [mm]", "depth [%]", "log distance [m]"]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            
    df["clock orientation"] = df["clock orientation"].apply(convert_clock_orientation)
    df["clock orientation"] = pd.to_numeric(df["clock orientation"], errors="coerce")
    
    df["component/anomaly type"] = df["component/anomaly type"].astype(str)
    
    # Drop rows where essential matching data is missing
    df = df.dropna(subset=["log distance [m]"])
    
    return df

# Function to convert "clock orientation" to degrees
def convert_clock_orientation(val):
    try:
        if isinstance(val, str):
            val = val.strip()
            if ":" in val:
                hours, minutes = map(int, val.split(":"))
                return (hours % 12) * 30 + (minutes / 60) * 30
        elif isinstance(val, (pd.Timestamp, time)):
            return (val.hour % 12) * 30 + (val.minute / 60) * 30
        elif isinstance(val, (int, float)):
            return val
        return np.nan
    except Exception as e:
        return np.nan

#function to convert mm to degrees based on pipe diameter
def mm_to_deg(width_mm, pipe_diameter_mm):
    """Convert anomaly width in mm to degrees using the pipe diameter."""
    circumference = np.pi * pipe_diameter_mm
    return (width_mm / circumference) * 360 if pipe_diameter_mm > 0 else 0

# Function to detect outliers across different years using Isolation Forest
@st.cache_data
def detect_outliers_across_years(historical_data, contamination):
    results = []
    for year, df in historical_data.items():
        features = ["log distance [m]", "clock orientation"]
        scaler = StandardScaler()
        X = scaler.fit_transform(df[features])

        model = IsolationForest(contamination=contamination, random_state=42)
        outlier_scores = model.fit_predict(X)
        df["Outlier"] = ["Yes" if score == -1 else "No" for score in outlier_scores]
        df["Outlier_Score"] = model.decision_function(X)  # Save the anomaly score
        df["Year"] = year
        results.append(df)

    combined_df = pd.concat(results).reset_index(drop=True)
    return combined_df

# Function that classifies anomalies based on severity
def classify_anomalies(combined_df):
    # Create anomaly severity classification based on outlier score
    conditions = [
        (combined_df["Outlier"] == "Yes") & (combined_df["Outlier_Score"] < -0.3),
        (combined_df["Outlier"] == "Yes") & (combined_df["Outlier_Score"] >= -0.3)
    ]
    choices = ["Severe", "Moderate"]
    combined_df["Anomaly_Severity"] = np.select(conditions, choices, default="None")
    return combined_df

# Function to plot the most outlier-heavy data points
def plot_most_outliers(combined_df):
    # Create a single figure with all years combined
    fig = px.scatter(
        combined_df, 
        x="log distance [m]", 
        y="clock orientation",
        color="Year",  # Color by year
        title="Outlier Distribution Across All Years",
        labels={"log distance [m]": "Distance [m]", "clock orientation": "Clock Orientation"},
        template="plotly_white", 
        hover_data=["component/anomaly type", "Anomaly_Severity", "Year"],
        category_orders={"Year": sorted(combined_df["Year"].unique())}
    )
    
    # Configure zoom and layout
    fig.update_layout(
        dragmode='zoom',
        xaxis=dict(fixedrange=False),
        yaxis=dict(fixedrange=False),
        height=600,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        )
    )
    
    # Add rectangle shapes for zoomable anomalies
    shapes = []
    for _, row in combined_df.iterrows():
        if row["Outlier"] == "Yes":
            shapes.append(dict(
                type="rect",
                xref="x", yref="y",
                x0=row["log distance [m]"] - 0.5,
                x1=row["log distance [m]"] + 0.5,
                y0=row["clock orientation"] - 5,
                y1=row["clock orientation"] + 5,
                fillcolor="rgba(255, 255, 0, 0.4)",
                line=dict(width=0)
            ))
    
    fig.update_layout(shapes=shapes)
    st.plotly_chart(fig, use_container_width=True)

# Function to generate outlier summary table
def generate_outlier_summary(combined_df):
    summary = combined_df.groupby("Year")["Outlier"].value_counts(normalize=True).unstack() * 100
    summary = summary.rename(columns={"Yes": "% Outliers", "No": "% Normal"}).fillna(0)
    return summary

# Add this function to plot outlier trends across years
def plot_outlier_trends(combined_df):
    outlier_trends = combined_df.groupby("Year")["Outlier"].value_counts(normalize=True).unstack().fillna(0)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=outlier_trends.index, y=outlier_trends["Yes"]*100, 
                             mode='lines+markers', name='Outliers %'))
    fig.update_layout(
        title="Outlier Trends Across Years", 
        xaxis_title="Year", 
        yaxis_title="Percentage of Outliers (%)",
        template="plotly_white"
    )
    st.plotly_chart(fig, use_container_width=True)

# Add this function to generate a heatmap of anomalies
def plot_anomaly_heatmap(combined_df):
    # Create distance bins and clock orientation bins without using Interval objects
    distance_min = combined_df['log distance [m]'].min()
    distance_max = combined_df['log distance [m]'].max()
    distance_bins = np.linspace(distance_min, distance_max, 21)
    
    orientation_min = combined_df['clock orientation'].min()
    orientation_max = combined_df['clock orientation'].max()
    orientation_bins = np.linspace(orientation_min, orientation_max, 13)
    
    # Get bin indices instead of Interval objects
    combined_df['distance_bin'] = np.digitize(combined_df['log distance [m]'], distance_bins)
    combined_df['orientation_bin'] = np.digitize(combined_df['clock orientation'], orientation_bins)
    
    # Group by distance bin and orientation bin, count outliers
    heatmap_data = (combined_df[combined_df['Outlier'] == 'Yes']
                     .groupby(['distance_bin', 'orientation_bin'])
                     .size()
                     .reset_index(name='count'))
    
    # Create a pivot table using integer bin indices
    pivot_data = heatmap_data.pivot(index='distance_bin', columns='orientation_bin', values='count').fillna(0)
    
    fig = px.imshow(
        pivot_data, 
        labels=dict(x="Clock Orientation Bin", y="Distance Bin", color="Anomaly Count"),
        title="Anomaly Distribution Heatmap",
        color_continuous_scale="Viridis"
    )
    st.plotly_chart(fig, use_container_width=True)


# Improved function to count and compare weld anomalies across years
def weld_error_summary(historical_data):
    weld_counts = {}
    
    for year, df in historical_data.items():
        # More flexible matching - use contains instead of exact match
        count = df[df["component/anomaly type"].str.lower().str.contains("weld")].shape[0]
        weld_counts[year] = count

    if not weld_counts or all(count == 0 for count in weld_counts.values()):
        st.warning("No weld entries found in any of the datasets. Check if weld entries have a different label.")
        min_year = list(weld_counts.keys())[0] if weld_counts else "N/A"
        min_count = 0
    else:
        min_year = min(weld_counts, key=weld_counts.get)
        min_count = weld_counts[min_year]

    st.subheader("Weld Count Summary")
    result_data = []
    for year, count in weld_counts.items():
        diff = count - min_count
        pct_change = (diff / min_count) * 100 if min_count > 0 else 0
        result_data.append((year, count, diff, pct_change))

    result_df = pd.DataFrame(result_data, columns=["Year", "Weld Count", "+/-", "% Change"])
    st.dataframe(result_df)
    
    return result_df

# Improved function to pair welds by proximity across years
def match_welds_across_years(historical_data, tolerance=0.05):
    years = sorted(historical_data.keys())
    all_pairs = []

    for i in range(len(years)-1):
        year_a = years[i]
        year_b = years[i+1]

        # More flexible matching for welds
        df_a = historical_data[year_a][historical_data[year_a]["component/anomaly type"].str.lower().str.contains("weld")]
        df_b = historical_data[year_b][historical_data[year_b]["component/anomaly type"].str.lower().str.contains("weld")]

        distances_a = df_a["log distance [m]"].values.reshape(-1, 1) if df_a.shape[0] > 0 else np.array([]).reshape(-1, 1)
        distances_b = df_b["log distance [m]"].values.reshape(-1, 1) if df_b.shape[0] > 0 else np.array([]).reshape(-1, 1)

        if distances_a.shape[0] == 0 or distances_b.shape[0] == 0:
            all_pairs.append((f"{year_a}-{year_b}", len(df_a), 0, len(df_a)))
            continue

        # Improved error handling for NearestNeighbors
        try:
            model = NearestNeighbors(radius=tolerance)
            model.fit(distances_b)
            matches = model.radius_neighbors(distances_a, return_distance=False)
            pair_count = sum([1 for match in matches if len(match) > 0])
        except Exception as e:
            st.error(f"Error in matching algorithm: {e}")
            pair_count = 0
            
        all_pairs.append((f"{year_a}-{year_b}", len(df_a), pair_count, len(df_a) - pair_count))

    st.subheader("Weld Matching Results")
    pair_df = pd.DataFrame(all_pairs, columns=["Year Pair", "Original Count", "Matched", "Unmatched"])
    st.dataframe(pair_df)
    
    # Add visualization only if there are welds
    if any(row[1] > 0 for row in all_pairs):
        fig = px.bar(
            pair_df, x="Year Pair", y=["Matched", "Unmatched"],
            title="Matched vs Unmatched Welds Between Consecutive Years",
            barmode="stack"
        )
        st.plotly_chart(fig, use_container_width=True)
    
    return pair_df

# Function to perform statistical tests between years
def compare_distributions(historical_data):
    years = sorted(historical_data.keys())
    results = []
    
    for i in range(len(years)-1):
        year_a, year_b = years[i], years[i+1]
        # KS test for log distance
        ks_distance, p_distance = stats.ks_2samp(
            historical_data[year_a]["log distance [m]"], 
            historical_data[year_b]["log distance [m]"]
        )
        # KS test for clock orientation
        ks_orient, p_orient = stats.ks_2samp(
            historical_data[year_a]["clock orientation"], 
            historical_data[year_b]["clock orientation"]
        )
        
        results.append({
            "Year Pair": f"{year_a}-{year_b}",
            "KS Stat (Distance)": round(ks_distance, 4),
            "p-value (Distance)": round(p_distance, 4),
            "Different? (Distance)": "Yes" if p_distance < 0.05 else "No",
            "KS Stat (Orientation)": round(ks_orient, 4),
            "p-value (Orientation)": round(p_orient, 4),
            "Different? (Orientation)": "Yes" if p_orient < 0.05 else "No"
        })
    
    results_df = pd.DataFrame(results)
    st.subheader("Statistical Comparison Between Years")
    st.dataframe(results_df)
    
    return results_df

# Function to filter and display data for a specific segment
def filter_and_display_segment(combined_df, year, segment=None):
    """Efficiently filter and display data for a selected segment without reprocessing."""
    df_to_plot = combined_df[combined_df["Year"] == year]
    
    if segment != "All Segments" and segment is not None:
        df_to_plot = df_to_plot[df_to_plot["Segment"] == segment]
    
    title = f"Outliers in {year} - {segment if segment != 'All Segments' else 'All Segments'}"
    
    fig = px.scatter(
        df_to_plot,
        x="log distance [m]",
        y="clock orientation",
        color="Outlier",
        title=title,
        color_discrete_map={"Yes": "blue", "No": "red"},
        hover_data=["Outlier_Score", "component/anomaly type"]
    )
    st.plotly_chart(fig, use_container_width=True,key=f"segment_plot_{year}")


# Function to create weld-based segments
@st.cache_data
def create_weld_based_segments(historical_data):
    """Segment pipe data using welds as natural boundary points."""
    segmentation_results = {}
    
    for year, df in historical_data.items():
        # Find all weld positions
        weld_rows = df[df["component/anomaly type"].str.lower().str.contains("weld")]
        weld_positions = sorted(weld_rows["log distance [m]"].values)
        
        # Add start and end points if needed
        min_dist = df["log distance [m]"].min()
        max_dist = df["log distance [m]"].max()
        
        if len(weld_positions) == 0:
            segments = [(min_dist, max_dist, "Full-Pipe")]
        else:
            segments = []
            # Add segment before first weld if needed
            if weld_positions[0] > min_dist + 1:
                segments.append((min_dist, weld_positions[0], "Pre-Weld"))
                
            # Add segments between welds
            for i in range(len(weld_positions)-1):
                start = weld_positions[i]
                end = weld_positions[i+1]
                segments.append((start, end, f"W{i+1}-W{i+2}"))
                
            # Add segment after last weld if needed
            if weld_positions[-1] < max_dist - 1:
                segments.append((weld_positions[-1], max_dist, "Post-Weld"))
        
        segmentation_results[year] = segments
    
    return segmentation_results

# Function to detect outliers within each segment
@st.cache_data
def detect_outliers_by_segment(historical_data, segments, contamination=None):
    """Detect outliers within each segment separately."""
    results = []
    segment_stats = []
    
    for year, df in historical_data.items():
        year_segments = segments[year]
        
        for start, end, segment_name in year_segments:
            # Extract data for this segment
            segment_df = df[(df["log distance [m]"] >= start) & 
                           (df["log distance [m]"] < end)].copy()
            
            #if len(segment_df) < 10:  # Skip if too few points
            #    continue
                
            # Dynamic contamination based on segment size if not specified
            if contamination is None:
                segment_contamination = min(0.05, 10/len(segment_df))
            else:
                segment_contamination = contamination
                
            # Extract features for outlier detection
            features = ["log distance [m]", "clock orientation"]
            scaler = StandardScaler()
            X = scaler.fit_transform(segment_df[features])
            
            # Apply Isolation Forest
            model = IsolationForest(contamination=segment_contamination, random_state=42)
            outlier_scores = model.fit_predict(X)
            segment_df["Outlier"] = ["Yes" if score == -1 else "No" for score in outlier_scores]
            segment_df["Outlier_Score"] = model.decision_function(X)
            segment_df["Year"] = year
            segment_df["Segment"] = segment_name
            
            # Collect results
            results.append(segment_df)
            
            # Collect segment statistics
            total_points = len(segment_df)
            outlier_count = (segment_df["Outlier"] == "Yes").sum()
            segment_stats.append({
                "Year": year,
                "Segment": segment_name,
                "Start (m)": round(start, 2),
                "End (m)": round(end, 2),
                "Length (m)": round(end - start, 2),
                "Total Points": total_points,
                "Outliers": outlier_count,
                "Outlier %": round(100 * outlier_count / total_points, 2) if total_points > 0 else 0
            })
    
    # Combine all results
    combined_df = pd.concat(results).reset_index(drop=True) if results else pd.DataFrame()
    segment_stats_df = pd.DataFrame(segment_stats)
    
    return combined_df, segment_stats_df

#cache run ml corrosion prediction
@st.cache_data
def run_ml_corrosion_prediction(X_train, y_train, X_test, param_grid):
    rf = RandomForestRegressor(random_state=42)
    random_search = RandomizedSearchCV(
    rf, param_distributions=param_grid, 
    n_iter=20,  # try 20 combinations
    cv=3,       # reduce to 3-fold to speed up
    scoring='r2',
    random_state=42,
    n_jobs=-1
)
    random_search.fit(X_train, y_train)
    best_rf = random_search.best_estimator_
    y_pred = best_rf.predict(X_test)
    return best_rf, y_pred, random_search.best_params_

#cache run rule based defect matching
@st.cache_data
def cached_rule_based_defect_matching(historical_data, defect_tol_pct, pos_tol):
    matched_rows = []
    unmatched_rows = []
    years = sorted(historical_data.keys())

    for i, year in enumerate(years[:-1]):
        df1 = historical_data[year]
        df2 = historical_data[years[i+1]]
        
        # Filter for anomalies
        anomalies1 = df1[df1["component/anomaly type"].str.contains("anomaly", case=False, na=False)].copy()
        anomalies2 = df2[df2["component/anomaly type"].str.contains("anomaly", case=False, na=False)].copy()
        
        # Ensure numeric types are strictly enforced to avoid string arithmetic errors
        # Added depth [%] to ensure downstream calculations (like CGR) don't fail
        cols_to_numeric = ["width [mm]", "length [mm]", "log distance [m]", "clock orientation", "depth [%]"]
        for col in cols_to_numeric:
            if col in anomalies1.columns:
                anomalies1[col] = pd.to_numeric(anomalies1[col], errors='coerce')
            if col in anomalies2.columns:
                anomalies2[col] = pd.to_numeric(anomalies2[col], errors='coerce')
        
        # Drop rows where critical matching columns became NaN (depth is not critical for matching, but for analysis)
        anomalies1 = anomalies1.dropna(subset=["width [mm]", "length [mm]", "log distance [m]", "clock orientation"])
        anomalies2 = anomalies2.dropna(subset=["width [mm]", "length [mm]", "log distance [m]", "clock orientation"])

        if anomalies1.empty:
            continue
            
        if anomalies2.empty:
            # If second year has no anomalies, all of year 1 are unmatched
            for idx1, row1 in anomalies1.iterrows():
                unmatched_rows.append({
                    "Year": year, "Index": idx1, "Distance": row1["log distance [m]"], "Orientation": row1["clock orientation"],
                    "Width": row1["width [mm]"], "Length": row1["length [mm]"],"Depth": row1.get("depth [%]", np.nan)
                })
            continue

        # Prepare data for NearestNeighbors
        # We use Chebyshev distance to simulate the rectangular box check:
        # max(|x1-x2|, |y1-y2|) <= radius is equivalent to |x1-x2|<=radius AND |y1-y2|<=radius
        X1 = anomalies1[["log distance [m]", "clock orientation"]].values
        X2 = anomalies2[["log distance [m]", "clock orientation"]].values

        # Use NearestNeighbors for efficient spatial lookup
        # Chebyshev metric corresponds to the rectangular tolerance window
        nn = NearestNeighbors(radius=pos_tol, metric='chebyshev')
        nn.fit(X2)
        
        # radius_neighbors returns (distances, indices)
        # indices is an array of arrays, where each sub-array contains indices of neighbors in X2
        _, neighbor_indices = nn.radius_neighbors(X1)

        # Iterate over year 1 anomalies and their found spatial neighbors
        for j, (idx1, row1) in enumerate(anomalies1.iterrows()):
            candidates_idx = neighbor_indices[j]
            
            matched = False
            
            if len(candidates_idx) > 0:
                width_tol = row1["width [mm]"] * defect_tol_pct
                length_tol = row1["length [mm]"] * defect_tol_pct
                
                # Retrieve candidate rows from anomalies2 using the indices (iloc)
                candidates = anomalies2.iloc[candidates_idx]
                
                # Apply secondary filtering: Width and Length tolerances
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
    
    # Ensure columns exist even if empty
    if matched_df.empty:
        matched_df = pd.DataFrame(columns=[
            "Year1", "Index1", "Distance1", "Orientation1", "Width1", "Length1", "Depth1",
            "Year2", "Index2", "Distance2", "Orientation2", "Width2", "Length2", "Depth2"
        ])
    if unmatched_df.empty:
        unmatched_df = pd.DataFrame(columns=[
            "Year", "Index", "Distance", "Orientation", "Width", "Length", "Depth"
        ])
        
    return matched_df, unmatched_df


# Visualization functions for segmented analysis
def plot_segment_outlier_summary(segment_stats_df):
    """Plot a summary of outliers by segment."""
    fig = px.bar(
        segment_stats_df,
        x="Segment",
        y="Outlier %",
        color="Year",
        barmode="group",
        title="Outlier Percentage by Segment",
        text="Outlier %"
    )
    fig.update_traces(texttemplate='%{text:.2f}%', textposition='outside')
    st.plotly_chart(fig, use_container_width=True)

def plot_segment_scatter(combined_df, year, segment=None):
    """Plot scatter plot of a specific segment's data points."""
    df_to_plot = combined_df[combined_df["Year"] == year]
    
    if segment is not None:
        df_to_plot = df_to_plot[df_to_plot["Segment"] == segment]
    
    title = f"Outliers in {year} - {segment if segment else 'All Segments'}"
    
    fig = px.scatter(
        df_to_plot,
        x="log distance [m]",
        y="clock orientation",
        color="Outlier",
        title=title,
        color_discrete_map={"Yes": "blue", "No": "red"},
        hover_data=["Outlier_Score", "component/anomaly type"]
    )
    st.plotly_chart(fig, use_container_width=True,key=f"segment_distribution_plot_allyears")

# Folias model for ASME B31g
def folias_M(L, D, t, method):
    z = (L**2) / (D * t + 1e-12)
    if "Original" in method:
        M = np.where(z <= 20, 1 + 0.8 * (z**2)/(1 + 0.31*z**2), 1.0015 + 0.025*z)
    else:
        M = np.where(z <= 50, 1 + 0.6275*z - 0.003375*z**2, 0.032*(z**0.5)**3.3)
    return np.clip(M, 1.0, 50.0)

# Streamlit App UI with improved layout
st.markdown(
    """
    <div style="display: flex; align-items: center;">
        <img src="https://em-content.zobj.net/source/animated-noto-color-emoji/356/robot_1f916.gif" alt="Logo" style="width:50px; height:auto; margin-right: 15px;">
        <h1 style="margin: 0;">P-ILI ML: Inline Inspection Data Matching & Prediction</h1>
    </div>
    """,
    unsafe_allow_html=True
)


# Create sidebar for controls
with st.sidebar:
    st.header("Controls")
    st.info("ℹ️ Upload Excel files containing pipe sensor data from different years.")
    uploaded_files = st.file_uploader("Upload multiple Excel files", 
                                    accept_multiple_files=True, 
                                    type=['xlsx','csv'])
    
    # #outlier detection settings
    # st.markdown("---")
    # st.subheader("Outlier Detection Settings")
    # contamination = st.slider(
    #     "Select Contamination (Outlier Sensitivity)", 
    #     0.01, 0.10, 0.03, 0.01,
    #     help="Lower values are more strict in identifying outliers."
    # )
    contamination = 0.03
    
    # tolerance = st.slider(
    #     "Weld Matching Tolerance", 
    #     0.01, 0.20, 0.05, 0.01,
    #     help="Maximum distance difference to consider welds as matching between years."
    # )
    tolerance = 0.05

    #pipe geometry settings
    st.markdown("---")
    st.subheader("Pipe Geometry")
    inside_diameter_mm = st.number_input(
        "Inside Diameter (mm)", 
        min_value=1.0, 
        max_value=5000.0, 
        value=304.8,  # default value
        step=1.0,
        help="Enter the pipe's inside diameter in millimeters. Used for converting width [mm] to degrees."
    )

if uploaded_files:
    try:
        historical_data = {}

        # Load and process all files
        with st.spinner("Processing uploaded files..."):
            for uploaded_file in uploaded_files:
                file_name = uploaded_file.name
                year = "".join(filter(str.isdigit, file_name))

                # Read file based on extension
                if file_name.endswith(".csv"):
                    df = pd.read_csv(uploaded_file)
                elif file_name.endswith((".xls", ".xlsx")):
                    df = pd.read_excel(uploaded_file)
                else:
                    st.warning(f"Unsupported file type: {file_name}")
                    continue

                df = preprocess_data(df)
                historical_data[year] = df
                st.session_state.historical_data = historical_data
        
        # Create tabs for different analyses
        tab1, tab2, tab3, tab4, tab5, tab6, tab7= st.tabs([
            "📊 Overview",
            "🔧 Data Analysis", 
            "🔎 ILI Data Matching", 
            "🛡️ ILI Corrosion Rate & Prediction",
            "💡 RBI",
            "📈 Dual Panel Comparison",
            "CGR"
        ])
        
        # Tab 1: Data Overview
        with tab1:
            st.header("Uploaded Files Summary")
            
            for year, df in historical_data.items():
                with st.expander(f"File: {year} - {df.shape[0]} records"):
                    st.dataframe(df.head())
                    
                    # Show basic statistics
                    st.subheader("Basic Statistics")
                    st.dataframe(df.describe())
                    
                    # Show distribution of anomaly types
                    anomaly_counts = df["component/anomaly type"].value_counts()
                    fig = px.pie(
                        values=anomaly_counts.values, 
                        names=anomaly_counts.index,
                        title=f"Distribution of Anomaly Types - {year}"
                    )
                    st.plotly_chart(fig)

            # Determine global min/max depth across all years for slider range
            all_depths = []
            for df in historical_data.values():
                if "depth [%]" in df.columns:
                    all_depths.extend(df["depth [%]"].dropna().tolist())

            if all_depths:
                min_depth = float(np.nanmin(all_depths))
                max_depth = float(np.nanmax(all_depths))
            else:
                min_depth, max_depth = 0.0, 100.0  # Fallback if no depth data

            selected_min_depth, selected_max_depth = st.slider(
                'Select Depth Range [%]',
                min_value=min_depth,
                max_value=max_depth,
                value=(min_depth, max_depth)
            )
            st.write(f"Showing anomalies with depth between {selected_min_depth:.1f}% and {selected_max_depth:.1f}%")

            # Toggle weld markers
            st.checkbox(
                "Show weld positions",
                value=False,
                key="show_welds",
                help="Toggle weld markers on/off to reduce visual clutter"
            )

            # Determine the global min/max for distance across all years
            all_distances = pd.concat(
                [df["log distance [m]"] for df in historical_data.values()]
            ).dropna()

            min_distance, max_distance = all_distances.min(), all_distances.max()

            # Add Go to Distance UI
            with st.form(key="zoom_form"):
                col1, col2, col3, col4 = st.columns([2, 1, 1, 1])
                with col1:
                    goto_distance = st.number_input(
                        "Go to Distance (left edge, meters):",
                        min_value=min_distance,
                        max_value=max_distance,
                        value=min_distance,
                        step=1.0
                    )
                with col2:
                    zoom_width = st.number_input(
                        "Zoom width (meters):",
                        min_value=1.0,
                        max_value=max_distance - min_distance,
                        value=50.0,
                        step=1.0
                    )
                with col3:
                    view_mode = st.selectbox("View", ["2D Scatter", "3D Pipeline"], index=0)
                with col4:
                    go_button = st.form_submit_button("Go / Zoom")

            with st.spinner("Preparing scatter plots..."):
                progress_bar = st.progress(0)

            #set Y axis when zoom or go to distance
            all_y = []
            for df in historical_data.values():
                if "clock orientation" in df.columns:
                    all_y.extend(df["clock orientation"].dropna().tolist())
            if all_y:
                ymin = min(all_y)
                ymax = max(all_y)
            else:
                ymin, ymax = 0, 360

            for year, df in historical_data.items():
                # Filter for anomalies only
                anomaly_df = df[df["component/anomaly type"].str.lower().str.contains("anomaly", na=False)]
                # Filter by depth range if column exists
                if "depth [%]" in anomaly_df.columns:
                    anomaly_df = anomaly_df[
                        (anomaly_df["depth [%]"] >= selected_min_depth) &
                        (anomaly_df["depth [%]"] <= selected_max_depth)
                    ]
                if len(anomaly_df) == 0:
                    st.info(f"No anomalies found in {year} within selected depth range.")
                    continue

                fig = go.Figure()

                # Add anomaly points
                fig.add_trace(go.Scattergl(
                    x=anomaly_df["log distance [m]"],
                    y=anomaly_df["clock orientation"],
                    mode='markers',
                    marker=dict(color='blue', size=6),
                    name='Anomaly Center',
                    customdata=np.stack([
                    anomaly_df.get("length [mm]", pd.Series([None]*len(anomaly_df))),
                    anomaly_df.get("width [mm]", pd.Series([None]*len(anomaly_df))),
                    anomaly_df.get("depth [%]", pd.Series([None]*len(anomaly_df)))
                ], axis=-1),
                hovertemplate=
                    "Distance: %{x}<br>"+
                    "Orientation: %{y}<br>"+
                    "Length [mm]: %{customdata[0]:.2f}<br>"+
                    "Width [mm]: %{customdata[1]:.2f}<br>"+
                    "Depth [%]: %{customdata[2]}<br>"+
                    "<extra></extra>"
                ))

                x = anomaly_df["log distance [m]"]
                y = anomaly_df["clock orientation"]
                z = anomaly_df.get("depth [%]", pd.Series([0] * len(anomaly_df)))

                # Get weld positions for this year (only if enabled)
                if st.session_state.show_welds:
                    weld_positions = df[
                        df["component/anomaly type"].str.lower().str.contains("weld", na=False)
                    ]["log distance [m]"].dropna().unique()
                else:
                    weld_positions = []

                # Add rectangles for each anomaly
                shapes = []
                # for _, row in anomaly_df.iterrows():
                #     x = row["log distance [m]"]
                #     y = row["clock orientation"]
                #     length = row.get("length [mm]", 0) / 1000 if pd.notnull(row.get("length [mm]", 0)) else 0
                #     width_mm = row.get("width [mm]", 0) if pd.notnull(row.get("width [mm]", 0)) else 0
                #     width_deg = mm_to_deg(width_mm, inside_diameter_mm)
                #     x0 = x - length/2
                #     x1 = x + length/2
                #     y0 = y - width_deg/2
                #     y1 = y + width_deg/2
                #     shapes.append(dict(
                #         type="rect",
                #         xref="x", yref="y",
                #         x0=x0, x1=x1,
                #         y0=y0, y1=y1,
                #         line=dict(color="red"),
                #         fillcolor="rgba(0,0,0,0)",
                #         layer="above"
                #     ))

                # Add range slider for interactive zooming
                #fig.update_xaxes(
                #    rangeslider_visible=True,
                #    rangeslider_thickness=0.1
                #)

                #scatter plot loop
                if view_mode == "2D Scatter":
                    # --- Classic Scatter 2D ---
                    fig = go.Figure(go.Scattergl(
                        x=x,
                        y=y,
                        mode='markers',
                        marker=dict(color=z, colorscale="RdYlGn_r", size=6, colorbar=dict(title="Depth [%]")),
                        name="Anomaly Center",
                        hovertemplate="Distance: %{x:.2f} m<br>Orientation: %{y:.1f}°<br>Depth: %{marker.color:.2f}%<extra></extra>"
                    ))
                    if st.session_state.show_welds and len(weld_positions) > 0:
                        xs, ys = [], []

                        for x in weld_positions:
                            xs.extend([x, x, None])
                            ys.extend([ymin, ymax, None])

                        fig.add_trace(
                            go.Scattergl(
                                x=xs,
                                y=ys,
                                mode="lines",
                                line=dict(color="green", width=1, dash="dash"),
                                name="Welds",
                                hoverinfo="skip"
                            )
                        )

                    fig.update_layout(
                        title=f"Anomaly Distribution in {year}",
                        xaxis_title="Log Distance (m)",
                        yaxis_title="Clock Orientation (°)",
                        hovermode="closest",
                        height=650
                    )

                else:
                    # --- 3D Pipeline View (wrapped welds + realistic tube) ---
                    radius = 150  # approximate pipe radius for visualization
                    color_scale = "Turbo"

                    fig = go.Figure()

                    # --- 1. Plot anomalies as colored points around the pipe ---
                    fig.add_trace(go.Scatter3d(
                        x=x,  # pipe distance
                        y=np.cos(np.deg2rad(y)) * radius,
                        z=np.sin(np.deg2rad(y)) * radius,
                        mode="markers",
                        marker=dict(
                            size=4,
                            color=z,
                            colorscale=color_scale,
                            opacity=0.9,
                            colorbar=dict(title="Depth [%]")
                        ),
                        name="Anomalies",
                        hovertemplate="Distance: %{x:.2f} m<br>Depth: %{marker.color:.2f}%<extra></extra>"
                    ))

                    # --- 2. Add circular weld rings (wrapped) ---
                    if st.session_state.show_welds:
                        theta = np.linspace(0, 2 * np.pi, 60)
                        for weld_x in weld_positions:
                            fig.add_trace(go.Scatter3d(
                                x=[weld_x] * len(theta),
                                y=radius * np.cos(theta),
                                z=radius * np.sin(theta),
                                mode="lines",
                                line=dict(color="green", width=3),
                                name=f"Weld @ {weld_x:.2f} m",
                                hoverinfo="none"
                            ))

                    # --- 3. Optional: pipe body surface (gives solid tube look) ---
                    pipe_x = np.linspace(min(x), max(x), 80)
                    pipe_theta = np.linspace(0, 2 * np.pi, 50)
                    X, T = np.meshgrid(pipe_x, pipe_theta)
                    Y = radius * np.cos(T)
                    Z = radius * np.sin(T)
                    pipe_surface = go.Surface(
                        x=X, y=Y, z=Z,
                        showscale=False,
                        opacity=0.1,  # semi-transparent body
                        colorscale=[[0, "#CCCCCC"], [1, "#AAAAAA"]],
                        hoverinfo="none"
                    )
                    fig.add_trace(pipe_surface)

                    # --- 4. Layout configuration ---
                    fig.update_layout(
                        title=f"3D Pipeline View for {year}",
                        scene=dict(
                            xaxis_title="Pipe Length (m)",
                            yaxis_title="Circumference (cosθ)",
                            zaxis_title="Circumference (sinθ)",
                            xaxis=dict(backgroundcolor="rgb(240,240,240)"),
                            yaxis=dict(backgroundcolor="rgb(240,240,240)"),
                            zaxis=dict(backgroundcolor="rgb(240,240,240)"),
                            aspectmode="manual",
                            aspectratio=dict(x=5, y=1.5, z=1.5)
                        ),
                        height=700,
                        paper_bgcolor="rgb(250,250,250)",
                        plot_bgcolor="rgb(250,250,250)",
                        showlegend=False
                    )

                    progress_bar.progress(len(weld_positions))
                
                # 
                if st.session_state.get("xaxis_range") is not None and view_mode == "2D Scatter":
                    fig.update_xaxes(range=st.session_state.xaxis_range)
                    fig.update_yaxes(range=[ymin, ymax])

                st.plotly_chart(fig, use_container_width=True)
                
                # Set the x-axis range if Go button is pressed
                if go_button:
                    st.session_state.xaxis_range = [goto_distance, goto_distance + zoom_width]

                progress_bar.empty()
        
        if len(historical_data) > 1:
            # Tab 3: Outlier Analysis
            with tab3:                  
                # #sub menu global isolation forest anomaly matching
                # with st.expander("Isolation Forest Anomaly Matching", expanded=False):
                    
                #     st.subheader("Anomaly Matching Across Years")
                #     contamination_table = pd.DataFrame({
                #         "Contamination Value": ["0.01 (1%)", "0.03 (3%)", "0.05 (5%)", "0.10 (10%)"],
                #         "Effect": [
                #             "✅ Very strict: Only extreme anomalies are flagged",
                #             "⚖️ Balanced: Moderate number of anomalies detected",
                #             "🔍 Detects more anomalies: Some slight variations flagged",
                #             "❌ Highly sensitive: Even minor deviations are considered anomalies"
                #         ]
                #     })
                #     st.table(contamination_table)
                    
                #     if st.button("Run Global Isolation Forest"):
                #         st.session_state.run_global_isolation = True
                    
                #     if st.session_state.run_global_isolation:
                #         with st.spinner(f"Running Isolation Forest with contamination={contamination}... Please wait."):
                #             combined_df = detect_outliers_across_years(historical_data, contamination)
                #             combined_df = classify_anomalies(combined_df)
                        
                #         col1, col2 = st.columns(2)
                        
                #         with col1:
                #             st.subheader("Most Outlier-Heavy Year")
                #             plot_most_outliers(combined_df)
                        
                #         with col2:
                #             st.subheader("Outlier Trends")
                #             plot_outlier_trends(combined_df)
                        
                #         # Display summary table
                #         st.subheader("Outlier Summary by Year")
                #         summary_table = generate_outlier_summary(combined_df)
                #         st.dataframe(summary_table)
                        
                #         # Add anomaly heatmap
                #         st.subheader("Anomaly Distribution")
                #         plot_anomaly_heatmap(combined_df)
                        
                #         # Add anomaly severity breakdown
                #         st.subheader("Anomaly Severity Breakdown")
                #         severity_counts = combined_df.groupby(["Year", "Anomaly_Severity"]).size().reset_index(name="Count")
                #         fig = px.bar(
                #             severity_counts, 
                #             x="Year", 
                #             y="Count", 
                #             color="Anomaly_Severity",
                #             title="Anomaly Severity by Year",
                #             barmode="group"
                #         )
                #         st.plotly_chart(fig, use_container_width=True)
                        
                #         # Download button for outlier report
                #         st.subheader("Download Outlier Report")
                #         csv = combined_df.to_csv(index=False).encode('utf-8')
                #         st.download_button("Download Outlier Report", csv, "outliers_report.csv", "text/csv")
                
                # #sub menu isolation forest anomaly matching with segments
                # with st.expander("Isolation Forest Anomaly Matching within Segments", expanded=False):
                #     st.subheader("Segmented Anomaly Matching Analysis")
                
                #     st.write("""
                #     This analysis divides the pipe into segments based on weld positions and performs
                #     outlier detection within each segment.
                #     """)
                    
                #     # Only create segments and run detection if not already in session state
                #     if st.session_state.segments is None:
                #         with st.spinner("Creating weld-based segments..."):
                #             st.session_state.segments = create_weld_based_segments(historical_data)
                    
                #     segments = st.session_state.segments
                    
                #     # Check if segments were created
                #     has_segments = all(len(segs) > 0 for segs in segments.values())
                    
                #     if not has_segments:
                #         st.warning("Not enough weld markers found to create segments. Check your data.")
                #     else:
                #         # Show segment overview
                #         st.subheader("Segment Overview")
                    
                #     for year, year_segments in segments.items():
                #         segment_df = pd.DataFrame([
                #             {"Segment": seg_name, "Start (m)": round(start, 2), "End (m)": round(end, 2), 
                #             "Length (m)": round(end-start, 2)}
                #             for start, end, seg_name in year_segments
                #         ])
                        
                #         st.markdown(f"### 📁 Year {year} — {len(year_segments)} segments")
                #         st.dataframe(segment_df, height=300)
                    
                #     # Outlier detection settings
                #     st.subheader("Segment-Specific Outlier Detection")
                    
                #     segment_contamination = contamination
                #     st.info(f"Using global contamination value: {contamination}")
                    
                #     # Add a run analysis button to control when the expensive calculations happen
                #     run_analysis = st.button("Run Segmented Analysis",key=f"run_analysis_{year}") or st.session_state.segmented_results is not None
                    
                #     if run_analysis:
                #         # Only run detection if not already in session state
                #         if st.session_state.segmented_results is None:
                #             with st.spinner("Running segmented outlier detection... (this may take a moment)"):
                #                 combined_df, segment_stats_df = detect_outliers_by_segment(
                #                     historical_data, segments, 
                #                     segment_contamination
                #                 )
                #                 st.session_state.segmented_results = combined_df
                #                 st.session_state.segment_stats = segment_stats_df
                        
                #         # Use the cached results for display
                #         combined_df = st.session_state.segmented_results
                #         segment_stats_df = st.session_state.segment_stats
                        
                #         if len(segment_stats_df) > 0:
                #             # Display segment statistics
                #             st.subheader("Segment Statistics")
                #             st.dataframe(segment_stats_df)
                            
                #             # Plot summary
                #             st.subheader("Outlier Distribution by Segment")
                #             plot_segment_outlier_summary(segment_stats_df)
                            
                #             # Explore individual segments - THIS SECTION WILL BE MUCH FASTER NOW
                #             st.subheader("Explore Individual Segments")
                #             col1, col2 = st.columns(2)
                            
                #             with col1:
                #                 selected_year = st.selectbox("Select Year", sorted(historical_data.keys()))
                            
                #             with col2:
                #                 year_segments = [seg[2] for seg in segments[selected_year]]
                #                 selected_segment = st.selectbox("Select Segment", ["All Segments"] + year_segments)
                            
                #             # This function only filters existing data, doesn't rerun the analysis
                #             filter_and_display_segment(combined_df, selected_year, selected_segment)
                            
                #             # Plot for all years
                #             st.subheader("Outlier Distribution Across All Years")
                #             fig = px.scatter(
                #                 combined_df,
                #                 x="log distance [m]",
                #                 y="clock orientation",
                #                 color="Outlier",
                #                 title="Outlier Distribution Across All Years",
                #                 color_discrete_map={"Yes": "blue", "No": "red"},
                #                 hover_data=["Outlier_Score", "component/anomaly type","Year"]
                #             )
                #             fig.update_traces(marker=dict(size=5))
                #             st.plotly_chart(fig, use_container_width=True,key=f"segment_plot_allyears")

                #             # Download segmented results
                #             st.subheader("Download Segmented Analysis")
                #             csv = combined_df.to_csv(index=False).encode('utf-8')
                #             st.download_button("Download Segmented Results", csv, "segmented_outliers.csv", "text/csv")
                #         else:
                #             st.warning("No valid segments found for analysis. Please check your data.")

                
                #sub menu ruled based defect matching
                with st.expander("Rule Based Defect Matching", expanded=False):
                    st.subheader("Defect Matching Across All Years by Rule Based")

                    if 'historical_data' not in st.session_state or not st.session_state.historical_data:
                        st.warning("Please upload and preprocess data first.")
                    else:
                        with st.form("rule_matching_form"):
                            st.subheader("Rule Based Defect Matching Controls")
                            defect_tol_pct = st.slider(
                                "Width/Length Tolerance (%)", 
                                0.0, 15.0, 5.0, 0.5,
                                help="Allowed percentage difference in width and length between matched defects"
                            ) / 100
                            pos_tol = st.slider(
                                "Distance and Orientation Tolerance (%)", 
                                0.0, 15.0, 5.0, 0.5,
                                help="Allowed difference in log distance (meters) and clock orientation (degrees) between matched defects"
                            )
                            run_matching = st.form_submit_button("Run Defect Matching")

                        if run_matching or st.session_state.defect_matching_results is not None:
                            if run_matching or st.session_state.defect_matching_results is None:

                    
                                # Combine all years' anomalies into one DataFrame
                                all_anomalies = []
                                for year, df in st.session_state.historical_data.items():
                                    anomalies = df[df["component/anomaly type"].str.contains("anomaly", case=False, na=False)].copy()
                                    anomalies["Year"] = year
                                    anomalies["Original_Index"] = anomalies.index
                                    all_anomalies.append(anomalies)
                                if not all_anomalies:
                                    st.warning("No anomalies found in the uploaded data.")
                                    st.stop()
                                all_anomalies = pd.concat(all_anomalies, ignore_index=True)

                                # Ensure numeric
                                cols_to_numeric = ["width [mm]", "length [mm]", "log distance [m]", "clock orientation"]
                                for col in cols_to_numeric:
                                    all_anomalies[col] = pd.to_numeric(all_anomalies[col], errors="coerce")
                                    
                                all_anomalies = all_anomalies.dropna(subset=["width [mm]", "length [mm]", "log distance [m]", "clock orientation"])

                                # Find overlapping/matched defects between years
                                # For simplicity, match each defect to the next year only
                                matched_df, unmatched_df = cached_rule_based_defect_matching(st.session_state.historical_data, defect_tol_pct, pos_tol)
                                st.session_state["defect_matching_results_rule"] = (matched_df, unmatched_df)

                                # # Build the interactive plot
                                # fig = go.Figure()

                                # # Plot all boxes (unmatched: light red, matched: green)
                                # for idx, row in all_anomalies.iterrows():
                                #     length_m = row["length [mm]"] / 1000
                                #     width_deg = mm_to_deg(row["width [mm]"], inside_diameter_mm)
                                #     x0 = row["log distance [m]"] - length_m / 2
                                #     x1 = row["log distance [m]"] + length_m / 2
                                #     y0 = row["clock orientation"] - width_deg / 2
                                #     y1 = row["clock orientation"] + width_deg / 2
                                #     original_idx = row["Original_Index"]
                                #     year = row["Year"]
                                #     is_matched = (
                                #         ((matched_df["Index1"] == original_idx) & (matched_df["Year1"] == year)).any()
                                #         or
                                #         ((matched_df["Index2"] == original_idx) & (matched_df["Year2"] == year)).any()
                                #     )
                                #     fillcolor = "rgba(44,160,44,0.5)" if is_matched else "rgba(255,99,71,0.4)"
                                #     fig.add_shape(
                                #         type="rect",
                                #         x0=x0, x1=x1, y0=y0, y1=y1,
                                #         line=dict(color="green" if is_matched else "red", width=2),
                                #         fillcolor=fillcolor,
                                #         layer="above"
                                #     )
                                #     # Add invisible scatter point to enable hover
                                #     hover_text = (
                                #         f"Year: {row['Year']}<br>"
                                #         f"Distance: {row['log distance [m]']:.2f} m<br>"
                                #         f"Orientation: {row['clock orientation']}°<br>"
                                #         f"Width: {row['width [mm]']} mm<br>"
                                #         f"Length: {row['length [mm]']} mm<br>"
                                #         f"Depth: {row.get('depth [%]', 'N/A')}%<br>"
                                #         f"Match: {'Yes' if is_matched else 'No'}"
                                #     )
                                #     fig.add_trace(go.Scattergl(
                                #         x=[row["log distance [m]"]],
                                #         y=[row["clock orientation"]],
                                #         mode="markers",
                                #         marker=dict(size=10, color='rgba(0,0,0,0)'),  # invisible
                                #         hoverinfo="text",
                                #         hovertext=hover_text,
                                #         showlegend=False
                                #     ))

                                # # Legend
                                # fig.add_trace(go.Scattergl(
                                #     x=[None], y=[None],
                                #     mode='markers',
                                #     marker=dict(color="rgba(44,160,44,0.5)", size=15, symbol='square'),
                                #     name="Matched Defect"
                                # ))
                                # fig.add_trace(go.Scattergl(
                                #     x=[None], y=[None],
                                #     mode='markers',
                                #     marker=dict(color="rgba(255,99,71,0.4)", size=15, symbol='square'),
                                #     name="Unmatched Defect"
                                # ))

                                # fig.update_layout(
                                #     title="All Years Defect Matching",
                                #     xaxis_title="Log Distance (m)",
                                #     yaxis_title="Clock Orientation (deg)",
                                #     showlegend=True,
                                #     hovermode='closest',
                                #     height=700
                                # )

                                # st.plotly_chart(fig, use_container_width=True)
                                
                                st.write("**Rule Based Defect Matching Visualization**")
                                # Create figure static plot
                                fig, ax = plt.subplots(figsize=(12, 8))

                                # Plot all boxes (unmatched: light red, matched: green)
                                for idx, row in all_anomalies.iterrows():
                                    length_m = row["length [mm]"] / 1000
                                    width_deg = mm_to_deg(row["width [mm]"], inside_diameter_mm)
                                    x0 = row["log distance [m]"] - length_m / 2
                                    y0 = row["clock orientation"] - width_deg / 2
                                    original_idx = row["Original_Index"]
                                    year = row["Year"]
                                    is_matched = (
                                        ((matched_df["Index1"] == original_idx) & (matched_df["Year1"] == year)).any()
                                        or
                                        ((matched_df["Index2"] == original_idx) & (matched_df["Year2"] == year)).any()
                                    )

                                    color = "green" if is_matched else "red"
                                    alpha = 0.7 if is_matched else 0.2

                                    rect = patches.Rectangle(
                                        (x0, y0), length_m, width_deg,
                                        linewidth=1, edgecolor=color, facecolor=color, alpha=alpha
                                    )
                                    ax.add_patch(rect)

                                # Set labels and title
                                ax.set_title("All Years Defect Matching")
                                ax.set_xlabel("Log Distance (m)")
                                ax.set_ylabel("Clock Orientation (deg)")
                                ax.grid(True)

                                # Create custom legends
                                matched_patch = patches.Patch(color="#00CC00", alpha=0.5, label="Matched Defect")
                                unmatched_patch = patches.Patch(color="#FF9999", alpha=0.2, label="Unmatched Defect")
                                ax.legend(handles=[matched_patch, unmatched_patch])

                                # Adjust axes
                                ax.set_xlim(all_anomalies["log distance [m]"].min() - 1, all_anomalies["log distance [m]"].max() + 1)
                                ax.set_ylim(0, 360)

                                # Display in Streamlit
                                st.pyplot(fig)

                                # Table of matched defects
                                st.subheader("Matched Defects Table")
                                if not matched_df.empty:
                                    # Show only first 10 columns for clarity
                                    display_cols = ["Year1", "Distance1", "Orientation1", "Width1", "Length1","Depth1", "Year2", "Distance2", "Orientation2", "Width2", "Length2","Depth2"]
                                    st.dataframe(matched_df[display_cols], use_container_width=True)

                                    # Normalize both DataFrames to have consistent columns
                                    matched_df["Match Status"] = "Matched"
                                    unmatched_df["Match Status"] = "Unmatched"

                                    # For consistency, add placeholder columns to unmatched
                                    unmatched_df["Year2"] = None
                                    unmatched_df["Distance2"] = None
                                    unmatched_df["Orientation2"] = None
                                    unmatched_df["Width2"] = None
                                    unmatched_df["Length2"] = None

                                    # Rename unmatched columns to match matched_df
                                    unmatched_df.rename(columns={
                                        "Year": "Year1",
                                        "Index": "Index1",
                                        "Distance": "Distance1",
                                        "Orientation": "Orientation1",
                                        "Width": "Width1",
                                        "Length": "Length1"
                                    }, inplace=True)

                                    # Combine both
                                    combined_df = pd.concat([matched_df, unmatched_df], ignore_index=True)

                                    # Export to CSV
                                    csv_buffer = io.StringIO()
                                    combined_df.to_csv(csv_buffer, index=False)
                                    csv_data = csv_buffer.getvalue()

                                    # Download button
                                    st.download_button(
                                        label="📥 Download Full Defect Report (Matched + Unmatched)",
                                        data=csv_data,
                                        file_name="defect_matching_full_report.csv",
                                        mime="text/csv"
                                    )

                                else:
                                    st.info("No matched defects found with the selected tolerance.")

                                st.write(f"**Matching tolerance:** {defect_tol_pct*100:.1f}% (affects both width and length) + {pos_tol:.1f}% (affects both distance and orientation)")
                                total = len(matched_df) + len(unmatched_df)
                                if total > 0:
                                    pct_matched = 100 * len(matched_df) / total
                                    pct_unmatched = 100 * len(unmatched_df) / total
                                    st.markdown(
                                        f"**Persentase Matched:** {pct_matched:.1f}% ({len(matched_df)}) &nbsp;&nbsp;|&nbsp;&nbsp; "
                                        f"**Persentase Unmatched:** {pct_unmatched:.1f}% ({len(unmatched_df)})"
                                    )
                                else:
                                    st.info("Tidak ada data defect yang bisa dihitung persentasenya.")

                            
                            matched_df, unmatched_df = st.session_state["defect_matching_results_rule"]

                with st.expander("Siamese Defect Matching", expanded=False):
                    st.subheader("Defect Matching Across Years using Siamese Neural Network to look for Feature Similarity")

                    # 1. Gather all anomalies from all years
                    all_anomalies = []
                    for year, df in st.session_state.historical_data.items():
                        anomalies = df[df["component/anomaly type"].str.contains("anomaly", case=False, na=False)].copy()
                        anomalies["Year"] = year
                        anomalies["SourceIndex"] = anomalies.index  # Save original index for merging later
                        all_anomalies.append(anomalies)
                    if not all_anomalies:
                        st.warning("No anomalies found in the uploaded data.")
                        st.stop()
                    all_anomalies = pd.concat(all_anomalies, ignore_index=True)

                    # 2. Select and clean features
                    features = ["log distance [m]", "clock orientation", "width [mm]", "length [mm]"]
                    for col in features:
                        all_anomalies[col] = pd.to_numeric(all_anomalies[col], errors="coerce")
                    all_anomalies = all_anomalies.dropna(subset=features)

                    # 3. Normalize features
                    scaler = StandardScaler()
                    all_anomalies_norm = all_anomalies.copy()
                    all_anomalies_norm[features] = scaler.fit_transform(all_anomalies[features])

                    # 4. Apply custom weight to log distance to prioritize proximity
                    st.markdown("**Log Distance Influence**  \n1 = Data can be matched even if they are farther apart  \n10 = Matched data must be physically close")
                    distance_weight = st.slider("Log Distance Influence", 1.0, 10.0, 5.0, 0.5,label_visibility="collapsed")
                    all_anomalies_norm["log distance [m]"] *= distance_weight

                    st.markdown("---")

                    # 5. Siamese-like matching
                    matched_rows = []
                    unmatched_indices = set(all_anomalies_norm.index)
                    years = sorted(all_anomalies_norm["Year"].unique())
                    st.markdown("**Siamese Similarity**  \n0.10 = Very Strict (only nearly identical data are matched)  \n5.00 = Very Generous (large differences allowed)")
                    distance_threshold = st.slider("Siamese Similarity", 0.1, 5.0, 1.0, 0.1,label_visibility="collapsed")

                    for i, year in enumerate(years[:-1]):
                        df1 = all_anomalies_norm[all_anomalies_norm["Year"] == year]
                        df2 = all_anomalies_norm[all_anomalies_norm["Year"] == years[i+1]]
                        if df1.empty or df2.empty:
                            continue
                        nbrs = NearestNeighbors(n_neighbors=1, algorithm='auto').fit(df2[features])
                        distances, indices = nbrs.kneighbors(df1[features])
                        for idx1, (dist, idx2) in enumerate(zip(distances.flatten(), indices.flatten())):
                            if dist <= distance_threshold:
                                orig_idx1 = df1.iloc[idx1].name
                                orig_idx2 = df2.iloc[idx2].name
                                row1 = all_anomalies.loc[orig_idx1]
                                row2 = all_anomalies.loc[orig_idx2]
                                matched_rows.append({
                                    "Year1": row1["Year"], "Distance1": row1["log distance [m]"], "Orientation1": row1["clock orientation"],
                                    "Width1": row1["width [mm]"], "Length1": row1["length [mm]"], "Depth1": row1.get("depth [%]", np.nan),
                                    "Year2": row2["Year"], "Distance2": row2["log distance [m]"], "Orientation2": row2["clock orientation"],
                                    "Width2": row2["width [mm]"], "Length2": row2["length [mm]"], "Depth2": row2.get("depth [%]", np.nan),
                                    "Similarity_Distance": dist,
                                    "Δ Distance [m]": abs(row1["log distance [m]"] - row2["log distance [m]"]),
                                    "Match Status": "Matched"
                                })
                                unmatched_indices.discard(orig_idx1)
                                unmatched_indices.discard(orig_idx2)

                    matched_df = pd.DataFrame(matched_rows)
                    st.dataframe(matched_df)


                    # 5. Add unmatched anomalies
                    unmatched_rows = []
                    for idx in unmatched_indices:
                        row = all_anomalies.loc[idx]
                        unmatched_rows.append({
                            "Year1": row["Year"], "Distance1": row["log distance [m]"], "Orientation1": row["clock orientation"],
                            "Width1": row["width [mm]"], "Length1": row["length [mm]"], "Depth1": row.get("depth [%]", np.nan),
                            "Year2": None, "Distance2": None, "Orientation2": None,
                            "Width2": None, "Length2": None, "Depth2": None,
                            "Similarity_Distance": None,
                            "Match Status": "Unmatched"
                        })
                    unmatched_df = pd.DataFrame(unmatched_rows)

                    # 6. Combine and display
                    siamese_df = pd.DataFrame(matched_rows + unmatched_rows)
                    display_cols = [
                        "Year1", "Distance1", "Orientation1", "Width1", "Length1", "Depth1",
                        "Year2", "Distance2", "Orientation2", "Width2", "Length2", "Depth2",
                        "Similarity_Distance", "Match Status"
                    ]
                    st.write("**Defects matched across consecutive years using feature similarity (Siamese-style distance):**")
                    st.dataframe(siamese_df[display_cols], use_container_width=True)

                    # --- Normalize Siamese matched DataFrame for consistency ---
                    if "log distance [m]_1" in matched_df.columns:
                        matched_df["distance1"] = matched_df["log distance [m]_1"]
                    if "log distance [m]_2" in matched_df.columns:
                        matched_df["distance2"] = matched_df["log distance [m]_2"]

                    if "depth [%]_1" in matched_df.columns:
                        matched_df["Depth1"] = matched_df["depth [%]_1"]
                    if "depth [%]_2" in matched_df.columns:
                        matched_df["Depth2"] = matched_df["depth [%]_2"]

                    # Add year columns if not already present
                    if "Year1" not in matched_df.columns:
                        matched_df["Year1"] = year1
                    if "Year2" not in matched_df.columns:
                        matched_df["Year2"] = year2

                    #save to st.state
                    st.session_state["defect_matching_results_siamese"] = (matched_df, unmatched_df)

                    # 7.1 Plot matched and unmatched defects (ScatterGL)
                    st.write("**Siamese Defect Matching Visualization (ScatterGL)**")

                    fig = go.Figure()

                    # --- Matched Year1 (green circle) ---
                    fig.add_trace(go.Scattergl(
                        x=matched_df["Distance1"], y=matched_df["Orientation1"],
                        mode="markers",
                        marker=dict(color="green", size=7, symbol="circle"),
                        name="Matched Year1",
                        customdata=matched_df["Depth1"],
                        hovertemplate=(
                            "Year: %{text}<br>"
                            "Distance: %{x:.2f} m<br>"
                            "Orientation: %{y:.1f}°<br>"
                            "Depth: %{customdata}%<extra></extra>"
                        ),
                        text=matched_df["Year1"]
                    ))

                    # --- Matched Year2 (green square) ---
                    fig.add_trace(go.Scattergl(
                        x=matched_df["Distance2"], y=matched_df["Orientation2"],
                        mode="markers",
                        marker=dict(color="green", size=7, symbol="square"),
                        name="Matched Year2",
                        customdata=matched_df["Depth2"],
                        hovertemplate=(
                            "Year: %{text}<br>"
                            "Distance: %{x:.2f} m<br>"
                            "Orientation: %{y:.1f}°<br>"
                            "Depth: %{customdata}%<extra></extra>"
                        ),
                        text=matched_df["Year2"]
                    ))

                    # --- Unmatched Year1 (red circle) ---
                    if not unmatched_df.empty:
                        fig.add_trace(go.Scattergl(
                            x=unmatched_df["Distance1"], y=unmatched_df["Orientation1"],
                            mode="markers",
                            marker=dict(color="red", size=7, symbol="circle"),
                            name="Unmatched Year1",
                            customdata=unmatched_df["Depth1"],
                            hovertemplate=(
                                "Year: %{text}<br>"
                                "Distance: %{x:.2f} m<br>"
                                "Orientation: %{y:.1f}°<br>"
                                "Depth: %{customdata}%<extra></extra>"
                            ),
                            text=unmatched_df["Year1"]
                        ))

                        # --- Unmatched Year2 (red square) ---
                        fig.add_trace(go.Scattergl(
                            x=unmatched_df["Distance2"], y=unmatched_df["Orientation2"],
                            mode="markers",
                            marker=dict(color="red", size=7, symbol="square"),
                            name="Unmatched Year2",
                            customdata=unmatched_df["Depth2"],
                            hovertemplate=(
                                "Year: %{text}<br>"
                                "Distance: %{x:.2f} m<br>"
                                "Orientation: %{y:.1f}°<br>"
                                "Depth: %{customdata}%<extra></extra>"
                            ),
                            text=unmatched_df["Year2"]
                        ))

                    # --- Layout ---
                    fig.update_layout(
                        title="All Years Defect Matching (Siamese Similarity, ScatterGL)",
                        xaxis=dict(title="Log Distance (m)"),
                        yaxis=dict(title="Clock Orientation (deg)", range=[0, 360]),
                        height=700,
                        legend_title="Defect Category"
                    )

                    st.plotly_chart(fig, use_container_width=True)


                    total = len(matched_df) + len(unmatched_df)
                    if total > 0:
                        pct_matched = 100 * len(matched_df) / total
                        pct_unmatched = 100 * len(unmatched_df) / total
                        st.markdown(
                            f"**Persentase Matched:** {pct_matched:.1f}% ({len(matched_df)}) &nbsp;&nbsp;|&nbsp;&nbsp; "
                            f"**Persentase Unmatched:** {pct_unmatched:.1f}% ({len(unmatched_df)})"
                        )
                    else:
                        st.info("Tidak ada data defect yang bisa dihitung persentasenya.")

                    # 7. Download button
                    st.download_button(
                        label="Download Siamese Matching Report (CSV)",
                        data=siamese_df[display_cols].to_csv(index=False),
                        file_name="siamese_matching_full_report.csv",
                        mime="text/csv"
                    )
            
            # Tab 2: Weld Analysis
            with tab2:
                
                # First, let's print the unique values to help debugging
                with st.expander("Debug: Unique anomaly types in data", expanded=False):
                    for year, df in historical_data.items():
                        st.write(f"Year {year} unique values:")
                        st.write(df["component/anomaly type"].unique())

                with st.expander("Weld Position Analysis", expanded=False):
                    st.header("Weld Position Analysis")
                    weld_summary = weld_error_summary(historical_data)
                    
                    if 'historical_data' not in st.session_state or st.session_state.historical_data is None:
                        st.warning("Please upload and preprocess data first.")
                    else:
                        # Get weld data from all years
                        historical_data = st.session_state.historical_data
                        weld_positions_by_year = {}
                        for year, df in historical_data.items():
                            welds = df[df["component/anomaly type"].str.lower().str.contains("weld", na=False)]
                            weld_positions = welds["log distance [m]"].dropna().sort_values().unique()
                            weld_positions_by_year[year] = weld_positions

                        # Let user set matching tolerance
                        with st.form(key="weld_analysis_form"):
                            col1, col2 = st.columns([2, 3])
                            with col1:
                                tolerance = st.slider("Matching tolerance (meters)", 0.0, 1.0, 0.0,step=0.1)
                            with col2:
                                submitted = st.form_submit_button("Update Analysis")
                        
                        # Calculate unmatched welds
                        all_welds = np.concatenate(list(weld_positions_by_year.values()))
                        unmatched_welds_by_year = {}
                        for year, welds in weld_positions_by_year.items():
                            other_years_welds = np.concatenate(
                                [w for y, w in weld_positions_by_year.items() if y != year]
                            )
                            unmatched = []
                            for w in welds:
                                if not np.any(np.abs(other_years_welds - w) <= tolerance):
                                    unmatched.append(w)
                            unmatched_welds_by_year[year] = np.array(unmatched)

                        # Create visualization
                        color_cycle = plt.rcParams['axes.prop_cycle'].by_key()['color']
                        years = list(weld_positions_by_year.keys())
                        ymin, ymax = 0, 1  # y-limits for vertical lines

                        fig, ax = plt.subplots(figsize=(16, 5))

                        for idx, year in enumerate(years):
                            color = color_cycle[idx % len(color_cycle)]
                            welds = weld_positions_by_year[year]
                            unmatched = unmatched_welds_by_year[year]
                            # Plot all welds as solid or dotted lines
                            for x in welds:
                                ls = 'dotted' if x in unmatched else 'solid'
                                ax.axvline(x, ymin=0, ymax=1, color=color, linestyle=ls, linewidth=2, alpha=0.7)
                            # Add a label for the year (for legend)
                            ax.plot([], [], color=color, label=f'{year}')

                        # Legend for matched/unmatched
                        ax.plot([], [], color='black', linestyle='solid', label='Matched weld')
                        ax.plot([], [], color='black', linestyle='dotted', label='Unmatched weld')

                        ax.set_xlabel("Log Distance (m)")
                        ax.set_yticks([])
                        ax.set_title(f"Weld Position Comparison Across Years (Tolerance : {tolerance} m)")
                        ax.legend(loc='upper center', ncol=len(years)+2)
                        ax.set_xlim(
                            min(np.concatenate(list(weld_positions_by_year.values()))) - 5,
                            max(np.concatenate(list(weld_positions_by_year.values()))) + 5
                        )

                        plt.tight_layout()
                        st.pyplot(fig)
                        
                        # Show unmatched weld statistics
                        st.subheader("Unmatched Weld Statistics")
                        for year, unmatched in unmatched_welds_by_year.items():
                            total_welds = len(weld_positions_by_year[year])
                            unmatched_count = len(unmatched)
                            unmatched_pct = (unmatched_count / total_welds) * 100 if total_welds > 0 else 0
                            st.write(
                                f"**{year}**: {unmatched_count} unmatched welds "
                                f"({unmatched_pct:.1f}% of {total_welds} total welds)"
                            )
                            if unmatched_count > 0:
                                st.write(f"Positions: {', '.join(map(lambda x: f'{x:.1f}m', unmatched))}")
            
            # # Tab 4: Statistical Tests
            # with tab5:
            #     st.header("Statistical Analysis")
                
            #     st.write("""
            #     This tab shows statistical tests to compare distributions between consecutive years.
            #     A p-value < 0.05 indicates that the distributions are significantly different.
            #     """)
                
            #     compare_distributions(historical_data)
                
            #     # Add visualization for total records by year
            #     st.subheader("Total Records by Year")
            #     records_by_year = {year: df.shape[0] for year, df in historical_data.items()}
            #     records_df = pd.DataFrame(list(records_by_year.items()), columns=["Year", "Record Count"])
                
            #     fig = px.bar(
            #         records_df,
            #         x="Year",
            #         y="Record Count",
            #         title="Total Records by Year",
            #         text="Record Count"
            #     )
            #     fig.update_traces(texttemplate='%{text}', textposition='outside')
            #     st.plotly_chart(fig, use_container_width=True)

            with tab4:
                methods = []
                if "defect_matching_results_rule" in st.session_state:
                    methods.append("Rule Based")
                if "defect_matching_results_siamese" in st.session_state:
                    methods.append("Siamese")

                if not methods:
                    st.info("Please run at least one defect matching method in Tab 3 first.")
                    st.stop()

                selected_method = st.selectbox("Select defect matching method:", methods)

                if selected_method == "Rule Based":
                    matched_df, unmatched_df = st.session_state["defect_matching_results_rule"]
                elif selected_method == "Siamese":
                    matched_df, unmatched_df = st.session_state["defect_matching_results_siamese"]

                # Sub menu linear corrosion rate and future depth prediction
                with st.expander("Linear Corrosion Rate & Future Depth Prediction", expanded=False):
                    st.write("This section applies a linear corrosion rate model, assuming a constant rate of wall loss between two inspection years, to estimate future depth and remaining life.")

                    # Ask user for pipe thickness
                    pipe_thickness = st.number_input(
                        "Enter pipe wall thickness (mm):",
                        min_value=0.1,
                        value=12.7,
                        step=0.1
                    )

                    # Ask user for minimum required thickness (Tmin)
                    t_min = st.number_input(
                        "Enter minimum allowable pipe thickness, Tmin (mm):",
                        min_value=0.1,
                        value=2.0,   # <-- default Tmin
                        step=0.1,
                        help="Remaining life will be calculated until this minimum thickness is reached, not zero."
                    )

                    # Ensure required columns exist and are numeric
                    for col in ["Depth1", "Depth2"]:
                        if col not in matched_df.columns:
                            st.warning("Matched defects must include depth columns (Depth1, Depth2).")
                            st.stop()
                        # Fill missing/blank values with 1 and convert to numeric
                        matched_df[col] = matched_df[col].replace(["", " "], 1).fillna(1)
                        matched_df[col] = pd.to_numeric(matched_df[col], errors="coerce").fillna(1)

                    matched_df["Year1"] = pd.to_numeric(matched_df["Year1"], errors="coerce")
                    matched_df["Year2"] = pd.to_numeric(matched_df["Year2"], errors="coerce")

                    # Convert depth % to mm using user-supplied pipe thickness
                    matched_df["Depth1_mm"] = (matched_df["Depth1"] / 100) * pipe_thickness
                    matched_df["Depth2_mm"] = (matched_df["Depth2"] / 100) * pipe_thickness

                    # Exclude negative corrosion rate data points
                    neg_rate_mask = matched_df["Depth2_mm"] >= matched_df["Depth1_mm"]
                    excluded_linear = matched_df[~neg_rate_mask].copy()
                    matched_df = matched_df[neg_rate_mask].copy().reset_index(drop=True)

                    if matched_df.empty:
                        st.warning("All matched defects were excluded due to negative corrosion rate (Depth2 < Depth1). Linear and ML corrosion rate calculations are skipped, but Burst Pressure and Thinning analyses are still available below.")
                    
                    else:
                        # Calculate corrosion rate (mm/year)
                        matched_df["Corrosion_Rate_mm_per_year"] = (
                            (matched_df["Depth2_mm"] - matched_df["Depth1_mm"]) /
                            (matched_df["Year2"] - matched_df["Year1"])
                        )

                        # Explanation
                        st.write("**Corrosion rate is calculated as:**")
                        st.latex(r"\textbf{Corrosion Rate (mm/year)} = \frac{\text{Depth}_2 - \text{Depth}_1}{\text{Year}_2 - \text{Year}_1}")
                        st.latex(r"\textbf{Predicted Depth}_{\text{future}} = \text{Depth}_2 + \text{Corrosion Rate} \times (\text{Future Year} - \text{Year}_2)")

                        # Display table
                        st.subheader("Corrosion Rate Table (Values in mm)")
                        st.dataframe(
                            matched_df[
                                ["Distance1","Year1", "Depth1", "Depth1_mm","Distance2", "Year2", "Depth2", "Depth2_mm", "Corrosion_Rate_mm_per_year"]
                            ],
                            use_container_width=True
                        )
                        

                        # Predict future corrosion depth
                        future_year = st.number_input(
                            "Predict corrosion depth for year:",
                            min_value=int(matched_df["Year2"].max()) + 1,
                            value=int(matched_df["Year2"].max()) + 5,
                            step=1,
                        )
                        
                        # formula for remaining life
                        st.write("**Remaining Life Calculation (Based on Tmin):**")
                        st.latex(
                            r"\textbf{Remaining Life (years)} = \frac{(T_{pipe} - T_{min}) - \text{Predicted Depth}}{\text{Corrosion Rate (mm/year)}}"
                        )

                        matched_df["Predicted_Depth_mm"] = matched_df["Depth2_mm"] + matched_df["Corrosion_Rate_mm_per_year"] * (future_year - matched_df["Year2"])

                        # Remaining allowable metal before reaching Tmin
                        matched_df["Remaining_Allowable_mm"] = (
                            pipe_thickness - t_min - matched_df["Predicted_Depth_mm"]
                        )

                        # Remaining life until Tmin is reached
                        matched_df["Remaining_Years"] = (
                            matched_df["Remaining_Allowable_mm"] /
                            matched_df["Corrosion_Rate_mm_per_year"]
                        )
                        matched_df["Remaining_Years"] = matched_df["Remaining_Years"].apply(lambda x: round(x, 1) if x > 0 else 0)

                        # Show prediction table
                        st.subheader(f"Predicted Corrosion Depth in {future_year} (mm)")
                        st.dataframe(
                            matched_df[
                                ["Distance2", "Year2", "Depth2_mm", "Corrosion_Rate_mm_per_year", "Predicted_Depth_mm", "Remaining_Years"]
                            ],
                            use_container_width=True
                        )

                        # Summary: Minimum remaining life (exclude non-positive values)
                        valid_life_values = matched_df["Remaining_Years"]
                        valid_life_values = valid_life_values[valid_life_values > 0]

                        if not valid_life_values.empty:
                            min_remaining_life = valid_life_values.min()
                            st.metric("Minimum Remaining Life (Linear)", f"{min_remaining_life:.2f} years")
                        else:
                            st.info("No positive remaining life values to display.")

                        # Charts
                        st.subheader("Corrosion Rate Distribution (mm/year)")
                        st.bar_chart(matched_df["Corrosion_Rate_mm_per_year"].dropna())

                        st.subheader(f"Predicted Depth Distribution in {future_year} (mm)")
                        st.bar_chart(matched_df["Predicted_Depth_mm"].dropna())

                        # Save linear prediction data for RBI tab
                        matched_df["Standard_Remaining_Years"] = matched_df["Remaining_Years"]
                        st.session_state.linear_prediction_df = matched_df.copy()

                        # Download
                        st.download_button(
                            label="Download Corrosion Rate & Prediction Report (CSV)",
                            data=matched_df.to_csv(index=False),
                            file_name="corrosion_rate_prediction_report.csv",
                            mime="text/csv"
                        )

                
                # Submenu Machine Learning Corrosion Prediction
                with st.expander("Machine Learning Corrosion Prediction", expanded=False):
                    st.write("This section uses a Random Forest regression model to predict future corrosion depth in mm based on matched defect features.")

                    # Ensure required columns
                    required_cols = ["Year1", "Year2", "Depth1", "Depth2", "Width1", "Length1"]
                    for col in required_cols:
                        if col not in matched_df.columns:
                            st.warning(f"Missing required column: {col}")
                            st.stop()
                        matched_df[col] = pd.to_numeric(matched_df[col], errors="coerce")

                    # Handle missing Depth1 and Depth2
                    matched_df["Depth1"] = matched_df["Depth1"].fillna(1)
                    matched_df["Depth2"] = matched_df["Depth2"].fillna(1)

                    # User pipe thickness (mm)
                    pipe_thickness = st.number_input("Pipe Wall Thickness (mm)", min_value=1.0, value=12.7, step=0.1)

                    # Convert depth from percent to mm
                    #matched_df["Depth1_mm"] = (matched_df["Depth1"] / 100.0) * pipe_thickness
                    #matched_df["Depth2_mm"] = (matched_df["Depth2"] / 100.0) * pipe_thickness

                    # Feature engineering
                    matched_df["Years_Elapsed"] = matched_df["Year2"] - matched_df["Year1"]
                    features = ["Depth1_mm", "Width1", "Length1", "Years_Elapsed"]
                    X = matched_df[features].dropna()
                    y = matched_df.loc[X.index, "Depth2_mm"].dropna()

                    if matched_df.empty:
                        st.warning("All matched defects were excluded due to negative corrosion rate (Depth2 < Depth1). Linear and ML corrosion rate calculations are skipped, but Burst Pressure and Thinning analyses are still available below.")
                    
                    else:

                        if len(X) < 10:
                            st.info("Not enough data for ML training. At least 10 records required.")
                        
                        else:

                            # Train/test split
                            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

                            # Hyperparameter tuning
                            param_grid = {
                                'n_estimators': [100, 150],
                                'max_depth': [5, 10, 15],
                                'min_samples_split': [2, 5],
                                'min_samples_leaf': [1, 2],
                                'max_features': [None, 'sqrt']
                            }
                            
                            best_rf, y_pred, best_params = run_ml_corrosion_prediction(X_train, y_train, X_test, param_grid)

                            st.write(f"**Best Hyperparameters:** {best_params}")
                            

                            # Set a baseline future year (e.g., 5 years ahead)
                            baseline_year = int(matched_df["Year2"].max()) + 5

                            # Predict only once using baseline future year
                            baseline_pred_X = matched_df[["Depth1_mm", "Width1", "Length1", "Year1"]].copy()
                            baseline_pred_X["Years_Elapsed"] = baseline_year - baseline_pred_X["Year1"]
                            baseline_pred_X = baseline_pred_X[["Depth1_mm", "Width1", "Length1", "Years_Elapsed"]]
                            baseline_pred_depth = best_rf.predict(baseline_pred_X)

                            # Calculate ML corrosion rate from model
                            matched_df["ML_Corrosion_Rate_mm_per_year"] = (baseline_pred_depth - matched_df["Depth1_mm"]) / (baseline_year - matched_df["Year1"])

                            # Let user adjust future year
                            future_year = st.number_input(
                                "Predict corrosion depth for year (ML):",
                                min_value=int(matched_df["Year2"].max()) + 1,
                                value=baseline_year,
                                step=1,
                            )

                            # Linearly predict depth for user-selected year
                            matched_df["ML_Predicted_Depth_mm"] = matched_df["Depth1_mm"] + matched_df["ML_Corrosion_Rate_mm_per_year"] * (future_year - matched_df["Year1"])

                            # Calculate corrosion rate and remaining life
                            matched_df["ML_Corrosion_Rate_mm_per_year"] = (matched_df["ML_Predicted_Depth_mm"] - matched_df["Depth1_mm"]) / matched_df["Years_Elapsed"]
                            matched_df["ML_Remaining_Life_years"] = (pipe_thickness - matched_df["ML_Predicted_Depth_mm"]) / matched_df["ML_Corrosion_Rate_mm_per_year"]
                            matched_df["ML_Remaining_Life_years"] = matched_df["ML_Remaining_Life_years"].apply(lambda x: max(x, 0))  # cap negatives

                            # Show output
                            st.subheader(f"Predicted Corrosion Depths for {future_year} (mm)")
                            st.dataframe(
                                matched_df[["Year2", "Depth2", "Depth2_mm", "ML_Predicted_Depth_mm", "ML_Corrosion_Rate_mm_per_year", "ML_Remaining_Life_years"]],
                                use_container_width=True
                            )

                            # Plot
                            st.subheader("ML Predicted Depth Distribution (mm)")
                            st.bar_chart(matched_df["ML_Predicted_Depth_mm"].dropna())

                            # Show minimum remaining life
                            if not matched_df["ML_Remaining_Life_years"].dropna().empty:
                                valid_life = matched_df[matched_df["ML_Remaining_Life_years"] > 0]["ML_Remaining_Life_years"]
                                if not valid_life.empty:
                                    st.metric("Minimum Remaining Life (ML)", f"{valid_life.min():.2f} years")

                            # Save ML prediction result for RBI tab
                            matched_df["Standard_Remaining_Years"] = matched_df["ML_Remaining_Life_years"]
                            st.session_state.ml_prediction_df = matched_df.copy()

                            # Download
                            st.download_button(
                                label="Download ML Corrosion Prediction Report (CSV)",
                                data=matched_df.to_csv(index=False),
                                file_name="ml_corrosion_prediction_report.csv",
                                mime="text/csv"
                            )
                
                # # Sub menu: Burst Pressure CGA
                # with st.expander("Burst Pressure CGA", expanded=False):
                #     st.write("This section estimates remaining life based on predicted corrosion growth and API 579 burst pressure assessment.")

                #     required_cols = ["Length2", "Width2", "Depth2"]
                #     for col in required_cols:
                #         if col not in matched_df.columns:
                #             st.warning(f"Missing required column: {col}")
                #             st.stop()
                #         matched_df[col] = pd.to_numeric(matched_df[col], errors="coerce")

                #     df = matched_df.dropna(subset=required_cols).copy()
                    
                #     #check when the data too small or empty
                #     if df.empty:
                #         st.warning("No valid defect records found.")
                #     else:

                #         st.subheader("Pipeline Parameters")

                #         # User input for parameters
                #         with st.form("burst_cga_form"):
                #             st.subheader("Pipeline Parameters (Burst Pressure)")
                #             D_mm = st.number_input("Pipe Diameter D (mm)", min_value=100.0, value=inside_diameter_mm, key="burst_d")
                #             t_mm = st.number_input("Wall Thickness t (mm)", min_value=1.0, value=12.7, key="burst_t")
                #             MAOP = st.number_input("Maximum Allowable Operating Pressure (MAOP) [psi]", min_value=100, value=1000, key="burst_maop")
                #             SMYS = st.number_input("Specified Minimum Yield Strength (SMYS) [psi]", min_value=10000, value=52000, key="burst_sm")
                #             safety_factor = st.number_input("Safety Factor", min_value=1.0, max_value=2.0, value=1.1, step=0.05, key="burst_sf")

                #             run_cga = st.form_submit_button("Run Burst Pressure Analysis")

                #         if run_cga:
                #             # Convert D and t to inches
                #             D = D_mm / 25.4
                #             t = t_mm / 25.4

                #             # Convert depth from percent to mm
                #             df["Depth2_mm"] = df["Depth2"] * t_mm / 100

                #             # Feature engineering
                #             df["aspect_ratio"] = df["Length2"] / df["Width2"]
                #             df["volumetric_loss"] = df["Length2"] * df["Width2"] * df["Depth2_mm"]
                #             df["depth_ratio"] = df["Depth2_mm"] / t_mm
                #             df["pressure"] = 50  # Placeholder
                #             df["coating_age"] = np.random.randint(0, 20, len(df))

                #             # Model growth rate (simulated target)
                #             feature_cols = ["Length2", "Width2", "Depth2_mm", "pressure", "coating_age",
                #                             "aspect_ratio", "volumetric_loss", "depth_ratio"]
                #             X = df[feature_cols]
                #             y = np.abs(np.random.normal(0.2, 0.05, len(df)))  # Simulated growth

                #             model = RandomForestRegressor(n_estimators=100, random_state=42)
                #             model.fit(X, y)
                #             growth_pred = model.predict(X)

                #             # Clamp predicted growth to realistic range
                #             growth_pred = np.clip(growth_pred, 0.05, 1.5)  # mm/year

                #             # API 579 burst pressure formula
                #             def api_579_burst_pressure(d_in, t_in, D_in, SMYS_psi):
                #                 M = np.sqrt(1 + 0.8 * (d_in / t_in)**2)
                #                 Pf = (2 * SMYS_psi * t_in / D_in) * ((1 - 0.85 * d_in / t_in) / (1 - 0.85 * d_in / t_in / M))
                #                 return Pf

                #             # Remaining life simulation
                #             remaining_lives = []
                #             for idx, row in df.iterrows():
                #                 current_depth_mm = row["Depth2_mm"]
                #                 growth_rate_mm = growth_pred[idx]
                #                 life = 50  # max years

                #                 for year in range(1, 51):
                #                     depth_mm = current_depth_mm + growth_rate_mm * year
                #                     depth_in = depth_mm / 25.4
                #                     Pf = api_579_burst_pressure(depth_in, t, D, SMYS)
                #                     if Pf <= safety_factor * MAOP:
                #                         life = year
                #                         break

                #                 remaining_lives.append(life)

                #             df["Predicted_Growth_Rate"] = growth_pred
                #             df["Remaining_Life"] = remaining_lives

                #             st.subheader("Remaining Life Prediction (API 579)")
                #             st.caption("Note: Depth2 was converted from percent to mm using wall thickness.")
                #             st.dataframe(df[["Depth2_mm", "Predicted_Growth_Rate", "Remaining_Life"]]
                #                         .rename(columns={
                #                             "Depth2_mm": "Depth2 (mm)",
                #                             "Predicted_Growth_Rate": "Growth Rate (mm/yr)",
                #                             "Remaining_Life": "Remaining Life (yrs)"
                #                         }),
                #                         use_container_width=True)
                            
                #             # Show minimum remaining life
                #             st.metric("Minimum Remaining Life (Burst Pressure)", f"{df["Remaining_Life"].min():.2f} years")

                #             st.subheader("Remaining Life Distribution")
                #             # Bin Remaining Life values
                #             bins = range(0, 55, 5)
                #             labels = [f"{i}-{i+5}" for i in bins[:-1]]
                #             df["Life_Bin"] = pd.cut(df["Remaining_Life"], bins=bins, labels=labels, right=False)

                #             # Count frequencies and sort
                #             life_counts = df["Life_Bin"].value_counts().sort_index()

                #             # Prepare DataFrame
                #             life_chart_df = pd.DataFrame({
                #                 "Remaining Life Bin": life_counts.index.astype(str),
                #                 "Count": life_counts.values
                #             }).set_index("Remaining Life Bin")

                #             # Show bar chart
                #             st.bar_chart(life_chart_df)


                #             st.session_state.burst_cga_results = df

                #             st.download_button(
                #                 label="Download Burst Pressure CGA Report (CSV)",
                #                 data=df.to_csv(index=False),
                #                 file_name="burst_pressure_cga_report.csv",
                #                 mime="text/csv"
                #             )
                #         else:
                #             st.info("Fill in the pipeline parameters above and click the button to begin analysis.")

                
                # # sub menu thinning mechanism cga
                # with st.expander("Thinning Mechanism CGA", expanded=False):
                #     st.write("This section calculates remaining life for each matched defect based on wall thinning, using hoop stress and minimum wall thickness criteria.")

                #     df = matched_df.copy()
                #     df = df.dropna(subset=["Depth2"])  # Ensure valid data

                #     with st.form("thinning_form"):
                #         st.subheader("Pipeline Parameters (Thinning)")
                #         D_mm = st.number_input("Pipe Diameter D (mm)", min_value=100.0, value=inside_diameter_mm, key="thin_d")
                #         t_current_mm = st.number_input("Current Wall Thickness t (mm)", min_value=1.0, value=12.7, key="thin_t")
                #         t_min_mm = st.number_input("Minimum Required Thickness t_min (mm)", min_value=1.0, value=6.35, key="thin_t_min")
                #         P = st.number_input("Operating Pressure P [psi]", min_value=100, value=1000, key="thin_p")
                #         allowable_stress = st.number_input("Allowable Hoop Stress [psi]", min_value=10000, value=20000, key="thin_hoop")

                #         st.subheader("Operating Conditions")
                #         temperature = st.number_input("Temperature (°C)", value=80, key="thin_temp")
                #         flow_rate = st.number_input("Flow Rate (m/s)", value=10.0, key="thin_flow")
                #         coating_age = st.slider("Coating Age (years)", min_value=0, max_value=30, value=10, key="thin_coating")

                #         run_thinning = st.form_submit_button("Run Thinning Analysis")

                #     if run_thinning:
                #         # Convert to inches
                #         D = D_mm / 25.4
                #         t_current = t_current_mm / 25.4
                #         t_min = t_min_mm / 25.4

                #         # Simulate training data and train model
                #         np.random.seed(42)
                #         train_data = pd.DataFrame({
                #             'temp': np.random.normal(80, 10, 500),
                #             'flow_rate': np.random.normal(10, 2, 500),
                #             'coating_age': np.random.randint(0, 20, 500),
                #             'thinning_rate': np.abs(np.random.normal(0.02, 0.005, 500))  # in/year
                #         })

                #         feature_cols = ['temp', 'flow_rate', 'coating_age']
                #         model = RandomForestRegressor(n_estimators=100, random_state=42)
                #         model.fit(train_data[feature_cols], train_data['thinning_rate'])

                #         # Assign input values per defect
                #         df["temp"] = temperature
                #         df["flow_rate"] = flow_rate
                #         df["coating_age"] = coating_age

                #         # Predict thinning rate
                #         X_test = df[feature_cols]
                #         thinning_rate = model.predict(X_test)
                #         thinning_rate = np.clip(thinning_rate, 0.005, 0.05)

                #         # Convert Depth2 to wall loss (mm and inches)
                #         df["Depth2_mm"] = df["Depth2"] * t_current_mm / 100
                #         df["Depth2_in"] = df["Depth2_mm"] / 25.4

                #         # Adjust t_current per defect
                #         df["t_current_local"] = t_current - df["Depth2_in"]
                #         df["t_current_local"] = df["t_current_local"].clip(lower=0.01)

                #         # Final thinning calculations
                #         df["Thinning_Rate_in_per_year"] = thinning_rate
                #         df["Remaining_Life_years"] = (df["t_current_local"] - t_min) / thinning_rate
                #         df["Wall_Thickness_EOL"] = df["t_current_local"] - df["Thinning_Rate_in_per_year"] * df["Remaining_Life_years"]
                #         df["Hoop_Stress_EOL_psi"] = (P * D) / (2 * df["Wall_Thickness_EOL"])
                #         df["Hoop_Stress_Exceeded"] = df["Hoop_Stress_EOL_psi"] > allowable_stress

                #         # Display results
                #         st.subheader("Thinning Analysis Results (per defect)")
                #         display_cols = [
                #             "Depth2", "Depth2_mm", "Thinning_Rate_in_per_year", "Remaining_Life_years",
                #             "Wall_Thickness_EOL", "Hoop_Stress_EOL_psi", "Hoop_Stress_Exceeded"
                #         ]
                #         st.dataframe(df[display_cols].round(3), use_container_width=True)

                #         st.session_state.thinning_cga_results = df

                #         # Show minimum remaining life
                #         st.metric("Minimum Remaining Life (Thinning Mechanism)", f"{df["Remaining_Life_years"].min():.2f} years")

                #         # Add these columns for the report
                #         report_cols = [
                #             "Year1", "Year2","Distance1", "Distance2", "Orientation1","Orientation1", "Depth2", "Depth2_mm",
                #             "Pipe_Diameter_mm", "Current_Wall_Thickness_mm", "Minimum_Required_Thickness_mm",
                #             "Operating_Pressure_psi", "Allowable_Hoop_Stress_psi",
                #             "Temperature_C", "Flow_Rate_mps", "Coating_Age_years",
                #             "t_current_local", "Thinning_Rate_in_per_year", "Remaining_Life_years",
                #             "Wall_Thickness_EOL", "Hoop_Stress_EOL_psi", "Hoop_Stress_Exceeded"
                #         ]

                #         # Before saving, assign the pipeline/operating variables to each row:
                #         df["Pipe_Diameter_mm"] = D_mm
                #         df["Current_Wall_Thickness_mm"] = t_current_mm
                #         df["Minimum_Required_Thickness_mm"] = t_min_mm
                #         df["Operating_Pressure_psi"] = P
                #         df["Allowable_Hoop_Stress_psi"] = allowable_stress
                #         df["Temperature_C"] = temperature
                #         df["Flow_Rate_mps"] = flow_rate
                #         df["Coating_Age_years"] = coating_age

                #         # Download button with all details
                #         st.download_button(
                #             label="Download Detailed Thinning CGA Report (CSV)",
                #             data=df[report_cols].to_csv(index=False),
                #             file_name="thinning_cga_detailed_report.csv",
                #             mime="text/csv"
                #         )
                #     else:
                #         st.info("Adjust pipeline and operating conditions, then click the button to run thinning analysis.")

                #ASME B31G
                with st.expander("ASME B31G Assessment", expanded=False):
                    st.subheader("Remaining Strength Evaluation per ASME B31G (Original & Modified)")

                    # --- User Inputs ---
                    D_mm = st.number_input("Pipe Diameter (mm)", 100.0, 2000.0, 304.8, step=1.0)
                    t_mm = st.number_input("Wall Thickness (mm)", 1.0, 50.0, 12.7, step=0.1)
                    SMYS_MPa = st.number_input("SMYS (MPa)", 100.0, 700.0, 414.0, step=10.0)
                    MAOP_MPa = st.number_input("MAOP (MPa)", 0.1, 20.0, 8.0, step=0.1)
                    method = st.radio("Select ASME B31G Variant", ["Original (z≤20)", "Modified (z≤50)"], index=1)
                    unit = st.radio("Display Unit", ["MPa", "psig"], index=1, horizontal=True)

                    # --- Extract anomaly data ---
                    ili_df = df[df["component/anomaly type"].str.contains("anomaly", case=False, na=False)].copy()
                    if ili_df.empty:
                        st.warning("No anomaly data found in this dataset for ASME B31G analysis.")
                    else:
                        # --- Convert and compute base values ---
                        ili_df["depth [mm]"] = ili_df["depth [%]"] * t_mm / 100
                        ili_df["t_remaining"] = t_mm - ili_df["depth [mm]"]

                        # --- Folias bulging factor ---
                        def folias_M(L_mm, D_mm, t_mm, method):
                            z = (L_mm / (D_mm * t_mm) ** 0.5)
                            if method.startswith("Original"):
                                return np.where(z <= 20, np.sqrt(1 + 0.8 * z ** 2 / (1 + 0.31 * z ** 2)),
                                                1.001 * np.sqrt(1 + 0.31 * z ** 2))
                            else:  # Modified
                                return np.where(z <= 50, 1 + 0.6275 * z - 0.003375 * z ** 2,
                                                0.032 * z + 3.3)

                        ili_df["M"] = folias_M(ili_df["length [mm]"], D_mm, t_mm, method)

                        # --- Compute base pressures ---
                        Sf = 1.1 * SMYS_MPa
                        ili_df["P0 (MPa)"] = 2 * Sf * t_mm / D_mm
                        ili_df["Pf (MPa)"] = ili_df["P0 (MPa)"] * (
                            1 - 0.85 * ili_df["depth [mm]"] / t_mm
                        ) / (
                            1 - 0.85 * ili_df["depth [mm]"] / t_mm * (1 - 1 / ili_df["M"])
                        )

                        # --- Minimum safe wall thickness per ASME ---
                        ili_df["t_min_safe (mm)"] = MAOP_MPa * D_mm / (2 * Sf)
                        ili_df["Safety Margin (%)"] = (ili_df["Pf (MPa)"] / MAOP_MPa - 1) * 100

                        # --- Dual Unit Conversion ---
                        if unit == "psig":
                            ili_df["Pf_display"] = ili_df["Pf (MPa)"] * 145.038
                            MAOP_display = MAOP_MPa * 145.038
                            y_title = "Predicted Failure Pressure (psig)"
                        else:
                            ili_df["Pf_display"] = ili_df["Pf (MPa)"]
                            MAOP_display = MAOP_MPa
                            y_title = "Predicted Failure Pressure (MPa)"

                        # --- Visualization: Failure Pressure Distribution ---
                        fig1 = go.Figure(go.Scattergl(
                            x=ili_df["log distance [m]"],
                            y=ili_df["Pf_display"],
                            mode="markers",
                            marker=dict(
                                color=ili_df["Pf_display"],
                                colorscale="RdYlGn",
                                size=6,
                                colorbar=dict(title=y_title)
                            ),
                            text=[
                                f"Depth: {d:.2f} mm<br>M: {m:.2f}<br>Remaining: {tr:.2f} mm"
                                for d, m, tr in zip(ili_df["depth [mm]"], ili_df["M"], ili_df["t_remaining"])
                            ],
                            hoverinfo="text+x+y"
                        ))

                        fig1.add_hline(
                            y=MAOP_display,
                            line_dash="dash",
                            line_color="blue",
                            annotation_text=f"MAOP ({MAOP_display:.1f} {unit})",
                            annotation_position="top left"
                        )

                        fig1.update_layout(
                            title=f"Failure Pressure Distribution ({method})",
                            xaxis_title="Log Distance (m)",
                            yaxis_title=y_title,
                            height=500
                        )
                        st.plotly_chart(fig1, use_container_width=True)

                        # --- Visualization: Remaining Wall vs Safe Limit ---
                        fig2 = go.Figure()
                        fig2.add_trace(go.Scattergl(
                            x=ili_df["log distance [m]"],
                            y=ili_df["t_remaining"],
                            mode="markers",
                            marker=dict(
                                color=ili_df["Safety Margin (%)"],
                                colorscale="RdYlGn",
                                size=6,
                                colorbar=dict(title="Safety Margin (%)")
                            ),
                            name="Remaining Wall",
                            text=[
                                f"Remaining: {t:.2f} mm<br>Safe Min: {ts:.2f} mm<br>Safety Margin: {sm:.1f}%"
                                for t, ts, sm in zip(ili_df["t_remaining"], ili_df["t_min_safe (mm)"], ili_df["Safety Margin (%)"])
                            ],
                            hoverinfo="text+x+y"
                        ))

                        fig2.add_hline(
                            y=ili_df["t_min_safe (mm)"].iloc[0],
                            line_dash="dash",
                            line_color="blue",
                            annotation_text=f"ASME Safe Min = {ili_df['t_min_safe (mm)'].iloc[0]:.2f} mm",
                            annotation_position="top left"
                        )

                        fig2.update_layout(
                            title="Remaining Wall Thickness vs ASME Safe Limit",
                            xaxis_title="Log Distance (m)",
                            yaxis_title="Wall Thickness (mm)",
                            height=500
                        )
                        st.plotly_chart(fig2, use_container_width=True)

                        # --- Critical metrics summary ---
                        weakest = ili_df["Pf (MPa)"].min()
                        critical_section = ili_df.loc[ili_df["Pf (MPa)"].idxmin(), "log distance [m]"]
                        t_min_safe = ili_df["t_min_safe (mm)"].min()
                        t_remaining_min = ili_df["t_remaining"].min()

                        # Create 4 horizontal cards
                        col1, col2, col3, col4 = st.columns([2, 1, 1, 1])

                        with col1:
                            st.metric(
                                "Minimum Failure Pressure",
                                f"{weakest:.2f} MPa ({weakest * 145.038:.0f} psig)"
                            )

                        with col2:
                            st.metric("Critical Location", f"{critical_section:.2f} m")

                        with col3:
                            st.metric("ASME Safe Wall (t_min_safe)", f"{t_min_safe:.2f} mm")

                        with col4:
                            st.metric("Minimum Remaining Wall", f"{t_remaining_min:.2f} mm")


                        if t_remaining_min < t_min_safe:
                            st.error("⚠️ FFS STATUS: FAIL — Remaining wall thickness is below ASME safe limit.")
                        else:
                            st.success("✅ FFS STATUS: PASS — Pipe section meets ASME B31G requirements.")


                # Sub menu: Summary of Minimum Remaining Life
                with st.expander("Summary of Minimum Remaining Life", expanded=False):
                    st.write("This section summarizes the minimum remaining life predictions from all analysis methods for easy comparison.")
                    
                    # Initialize data storage for our summary
                    summary_data = {
                        "Analysis Method": [],
                        "Minimum Remaining Life (years)": [],
                        "Status": []
                    }
                    
                    # Check and collect data from Linear Corrosion Rate analysis
                        
                    # Linear method
                    if "Remaining_Years" in matched_df.columns:
                        valid_life_values = matched_df["Remaining_Years"]
                        valid_life_values = valid_life_values[valid_life_values > 0]
                        
                        if not valid_life_values.empty:
                            min_remaining_life = valid_life_values.min()
                            summary_data["Analysis Method"].append("Linear Corrosion Rate")
                            summary_data["Minimum Remaining Life (years)"].append(round(min_remaining_life, 2))
                            
                            # Add status based on remaining life
                            if min_remaining_life < 5:
                                summary_data["Status"].append("Critical")
                            elif min_remaining_life < 10:
                                summary_data["Status"].append("Warning")
                            else:
                                summary_data["Status"].append("Good")
                        else:
                            summary_data["Analysis Method"].append("Linear Corrosion Rate")
                            summary_data["Minimum Remaining Life (years)"].append("N/A")
                            summary_data["Status"].append("No Data")
                    
                    # ML method
                    if "ML_Remaining_Life_years" in matched_df.columns:
                        valid_life = matched_df[matched_df["ML_Remaining_Life_years"] > 0]["ML_Remaining_Life_years"]
                        if not valid_life.empty:
                            min_ml_life = valid_life.min()
                            summary_data["Analysis Method"].append("Machine Learning")
                            summary_data["Minimum Remaining Life (years)"].append(round(min_ml_life, 2))
                            
                            # Add status based on remaining life
                            if min_ml_life < 5:
                                summary_data["Status"].append("Critical")
                            elif min_ml_life < 10:
                                summary_data["Status"].append("Warning")
                            else:
                                summary_data["Status"].append("Good")
                        else:
                            summary_data["Analysis Method"].append("Machine Learning")
                            summary_data["Minimum Remaining Life (years)"].append("N/A")
                            summary_data["Status"].append("No Data")
                    
                    # Burst Pressure CGA results
                    if 'burst_cga_results' in st.session_state and st.session_state.burst_cga_results is not None:
                        df = st.session_state.burst_cga_results
                        if "Remaining_Life" in df.columns and not df.empty:
                            min_burst_life = df["Remaining_Life"].min()
                            summary_data["Analysis Method"].append("Burst Pressure CGA")
                            summary_data["Minimum Remaining Life (years)"].append(round(min_burst_life, 2))
                            
                            # Add status based on remaining life
                            if min_burst_life < 5:
                                summary_data["Status"].append("Critical")
                            elif min_burst_life < 10:
                                summary_data["Status"].append("Warning")
                            else:
                                summary_data["Status"].append("Good")
                        else:
                            summary_data["Analysis Method"].append("Burst Pressure CGA")
                            summary_data["Minimum Remaining Life (years)"].append("N/A")
                            summary_data["Status"].append("No Data")
                    
                    # Thinning Mechanism CGA results
                    if 'thinning_cga_results' in st.session_state and st.session_state.thinning_cga_results is not None:
                        df = st.session_state.thinning_cga_results
                        if "Remaining_Life_years" in df.columns and not df.empty:
                            min_thinning_life = df["Remaining_Life_years"].min()
                            summary_data["Analysis Method"].append("Thinning Mechanism CGA")
                            summary_data["Minimum Remaining Life (years)"].append(round(min_thinning_life, 2))
                            
                            # Add status based on remaining life
                            if min_thinning_life < 5:
                                summary_data["Status"].append("Critical")
                            elif min_thinning_life < 10:
                                summary_data["Status"].append("Warning")
                            else:
                                summary_data["Status"].append("Good")
                        else:
                            summary_data["Analysis Method"].append("Thinning Mechanism CGA")
                            summary_data["Minimum Remaining Life (years)"].append("N/A")
                            summary_data["Status"].append("No Data")
                    
                    # Create and display summary DataFrame
                    if summary_data["Analysis Method"]:
                        summary_df = pd.DataFrame(summary_data)
                        
                        # Display the summary table
                        st.subheader("Comparison of Minimum Remaining Life Predictions")
                        st.dataframe(summary_df, use_container_width=True)
                        
                        # Add visualization if there's data
                        valid_data = [x for x in summary_data["Minimum Remaining Life (years)"] if isinstance(x, (int, float))]
                        if valid_data:
                            
                            # Find overall minimum remaining life across all methods
                            overall_min = min(valid_data)
                            st.metric("Overall Minimum Remaining Life", f"{overall_min:.2f} years")
                            
                            # Add recommendation based on overall minimum
                            st.subheader("Recommendation")
                            if overall_min < 5:
                                st.error("Critical: Immediate inspection or replacement recommended within 1 year.")
                            elif overall_min < 10:
                                st.warning("Warning: Schedule inspection or maintenance within 2-3 years.")
                            else:
                                st.success("Good: Regular monitoring recommended, no immediate action required.")
                        
                        # Add download button for the summary
                        st.download_button(
                            label="Download Remaining Life Summary (CSV)",
                            data=summary_df.to_csv(index=False),
                            file_name="remaining_life_summary.csv",
                            mime="text/csv"
                        )
                    else:
                        st.info("Run at least one analysis method to generate a minimum remaining life summary.")

                # --- Corrosion Growth Rate Hotspot Visualization ---
                with st.expander("Corrosion Growth Rate Hotspot Map", expanded=False):
                    st.subheader("Identify Areas of Highest Corrosion Growth Rate")

                    # Use matched defects from previous step (Siamese or Rule-based)
                    matched_data = None
                    if "defect_matching_results_siamese" in st.session_state:
                        matched_data = st.session_state["defect_matching_results_siamese"][0]
                    elif "defect_matching_results_rule" in st.session_state:
                        matched_data = st.session_state["defect_matching_results_rule"][0]

                    if matched_data is not None and not matched_data.empty:
                        matched_df = matched_data.copy()

                        # Ensure numeric types
                        for col in ["Depth1", "Depth2", "Year1", "Year2"]:
                            matched_df[col] = pd.to_numeric(matched_df[col], errors="coerce")

                        # Calculate corrosion growth rate (CGR)
                        matched_df["CGR"] = (matched_df["Depth2"] - matched_df["Depth1"]) / (
                            matched_df["Year2"] - matched_df["Year1"]
                        )

                        # Clean invalid or negative growth
                        matched_df = matched_df.replace([np.inf, -np.inf], np.nan).dropna(subset=["CGR"])
                        matched_df = matched_df[matched_df["CGR"] > 0]

                        if not matched_df.empty:
                            # Sort by distance for smooth heatmap
                            matched_df = matched_df.sort_values("Distance1")

                            # Build heatmap
                            fig_cgr = go.Figure(data=go.Heatmap(
                                z=[matched_df["CGR"].values],
                                x=matched_df["Distance1"].values,
                                colorscale="RdYlGn_r",
                                colorbar=dict(
                                    title=dict(
                                        text="CGR (%/yr)", 
                                        side="right"  # instead of titleside
                                    )
                                ),
                                hovertemplate="Distance: %{x:.2f} m<br>CGR: %{z:.3f}%/yr<extra></extra>"
                            ))


                            fig_cgr.update_layout(
                                title="Corrosion Growth Rate Hotspots (Historical Matched Defects)",
                                xaxis_title="Log Distance [m]",
                                yaxis_title="",
                                yaxis=dict(showticklabels=False),
                                height=250,
                                margin=dict(l=40, r=40, t=60, b=40)
                            )

                            st.plotly_chart(fig_cgr, use_container_width=True)

                            # Top 5 hotspot table
                            top5 = matched_df.nlargest(5, "CGR")[["Distance1", "CGR"]]
                            st.write("**Top 5 Corrosion Growth Hotspots:**")
                            st.dataframe(top5.style.format({"Distance1": "{:.2f}", "CGR": "{:.3f}"}))
                        else:
                            st.info("No valid positive corrosion growth found between matched years.")
                    else:
                        st.info("Matched defect data not available. Please run matching in the previous step.")


            with tab5:
                st.title("RBI - Risk Based Inspection")

                # Step 1: Select prediction source
                prediction_source = st.selectbox(
                    "Select corrosion prediction source:",
                    ["Linear Corrosion Rate", "Machine Learning (Random Forest)"]
                )

                # Step 2: Load predicted data
                if prediction_source == "Linear Corrosion Rate":
                    df = st.session_state.get("linear_prediction_df")
                    if df is not None and "Remaining_Years" in df.columns:
                        df["Standard_Remaining_Years"] = df["Remaining_Years"]
                        df["Standard_Corrosion_Rate_mm_per_year"] = df["Corrosion_Rate_mm_per_year"]
                    else:
                        st.error("Missing required columns in linear prediction data.")
                        st.stop()
                else:
                    df = st.session_state.get("ml_prediction_df")
                    if df is not None and "ML_Remaining_Life_years" in df.columns:
                        df["Standard_Remaining_Years"] = df["ML_Remaining_Life_years"]
                        df["Standard_Corrosion_Rate_mm_per_year"] = df["ML_Corrosion_Rate_mm_per_year"]
                    else:
                        st.error("Missing required columns in ML prediction data.")
                        st.stop()

                # Step 3: Filter where Depth2 > 10%
                df = df[df["Depth2"] > 10].copy()
                if df.empty:
                    st.warning("No defects with Depth2 > 10% found.")
                    st.stop()

                # Step 4: Consequence of Failure
                st.subheader("Consequence of Failure (CoF)")
                consequence_level = st.selectbox("Select consequence category:", ["Low", "Medium", "High"])
                df["CoF"] = consequence_level

                # Step 5: Probability of Failure (PoF)
                def calculate_pof(remaining_years):
                    if remaining_years < 2:
                        return "High"
                    elif remaining_years < 5:
                        return "Medium"
                    else:
                        return "Low"

                df["PoF"] = df["Standard_Remaining_Years"].apply(calculate_pof)

                # Step 6: Risk Level
                def calculate_risk(pof, cof):
                    risk_matrix = {
                        ("High", "High"): "High", ("High", "Medium"): "High", ("High", "Low"): "Medium",
                        ("Medium", "High"): "High", ("Medium", "Medium"): "Medium", ("Medium", "Low"): "Low",
                        ("Low", "High"): "Medium", ("Low", "Medium"): "Low", ("Low", "Low"): "Low"
                    }
                    return risk_matrix.get((pof, cof), "Unknown")

                df["Risk_Level"] = df.apply(lambda row: calculate_risk(row["PoF"], row["CoF"]), axis=1)

                # Step 7: RBI Table
                st.subheader("RBI Assessment Table")
                st.dataframe(
                    df[["Distance2", "Depth2", "Depth2_mm", "Standard_Corrosion_Rate_mm_per_year", 
                        "Standard_Remaining_Years", "PoF", "CoF", "Risk_Level"]],
                    use_container_width=True
                )

                # Step 8: DF Projection Settings
                st.subheader("Damage Factor Projection (per weld log distance)")
                df_baseline = st.number_input("Initial Damage Factor", min_value=0.00001, value=0.00001, step=0.00001, format="%.8f")
                df_target = st.number_input("Damage Factor Target", min_value=0.00001, value=0.0001, step=0.00001, format="%.8f")
                growth_model = st.selectbox("Damage Growth Model", ["Linear", "Exponential"])

                # Projection range
                projection_years = 20
                current_year = datetime.now().year
                years = np.arange(current_year, current_year + projection_years + 1)

                # Step 9: DF Chart per Distance2
                # Get unique distances from filtered data
                available_distances = sorted(df["Distance2"].unique())

                selected_distance = st.selectbox("Select weld log distance to view DF chart:", available_distances)

                # Filter data for selected distance
                selected_group = df[df["Distance2"] == selected_distance]

                # Compute average corrosion rate
                corrosion_rate = selected_group["Standard_Corrosion_Rate_mm_per_year"].mean(skipna=True)

                if pd.isna(corrosion_rate) or corrosion_rate <= 0:
                    st.warning(f"Invalid corrosion rate for distance {selected_distance} m.")
                else:
                    # DF growth calculation
                    df_growth = []
                    for t in range(len(years)):
                        if growth_model == "Exponential":
                            df_val = df_baseline * np.exp(corrosion_rate * t)
                        else:
                            df_val = df_baseline + corrosion_rate * t
                        df_growth.append(df_val)

                    df_plan = [df_baseline] * len(years)
                    df_target_line = [df_target] * len(years)

                    fig, ax = plt.subplots()
                    ax.plot(years, df_growth, label="DF Projection", color='orange', marker='o')
                    ax.plot(years, df_plan, label="DF Plan", linestyle='--', color='blue')
                    ax.plot(years, df_target_line, label="DF Target", linestyle='--', color='gray')

                    # Annotate when DF crosses target
                    for i, val in enumerate(df_growth):
                        if val > df_target:
                            ax.annotate(f"{val:.5f}", (years[i], val), textcoords="offset points", xytext=(0, 10), ha='center')
                            ax.axvline(x=years[i], color='red', linestyle='--')
                            break

                    ax.set_title(f"Damage Factor Chart - Distance {selected_distance} m")
                    ax.set_xlabel("Year")
                    ax.set_ylabel("Damage Factor")
                    ax.set_xticks(years)
                    ax.set_xticklabels([str(y) for y in years], rotation=45, ha='right')
                    ax.grid(True)
                    ax.legend()
                    st.pyplot(fig)


                # Step 10: Download button
                st.download_button(
                    label="📥 Download RBI Assessment CSV",
                    data=df.to_csv(index=False),
                    file_name="rbi_risk_assessment.csv",
                    mime="text/csv"
                )

            with tab6:
                st.header("Dual Panel Anomaly Distribution by Year")

                years = sorted(historical_data.keys())
                if len(years) < 2:
                    st.warning("Please upload at least 2 years of data to compare.")
                else:
                    year1 = st.selectbox("Select top panel year", years, index=0)
                    year2 = st.selectbox("Select bottom panel year", years, index=1)

                    df1 = historical_data[year1]
                    df2 = historical_data[year2]

                    # Filter anomalies only
                    anomalies1 = df1[df1["component/anomaly type"].str.lower().str.contains("anomaly", na=False)]
                    anomalies2 = df2[df2["component/anomaly type"].str.lower().str.contains("anomaly", na=False)]

                    # Weld positions
                    welds1 = df1[df1["component/anomaly type"].str.lower().str.contains("weld", na=False)]["log distance [m]"].dropna().unique()
                    welds2 = df2[df2["component/anomaly type"].str.lower().str.contains("weld", na=False)]["log distance [m]"].dropna().unique()

                    # === Independent start inputs, synced span ===
                    # Default full span length
                    full_span = float(min(df1["log distance [m]"].max() - df1["log distance [m]"].min(),
                                        df2["log distance [m]"].max() - df2["log distance [m]"].min()))

                    st.subheader("Distance Range Selection")

                    col_top, col_bottom = st.columns(2)

                    with col_top:
                        st.markdown(f"**Top Panel ({year1})**")
                        top_start = st.number_input(f"{year1} Start [m]",
                                                    value=float(df1["log distance [m]"].min()),
                                                    step=10.0)
                    with col_bottom:
                        st.markdown(f"**Bottom Panel ({year2})**")
                        bottom_start = st.number_input(f"{year2} Start [m]",
                                                    value=float(df2["log distance [m]"].min()),
                                                    step=10.0)

                    # Window length (span) — fixed
                    span = st.number_input("Window Length [m]",
                                        value=full_span if full_span > 0 else 100.0,
                                        min_value=10.0, step=10.0)

                    # Auto-compute ends to keep spans equal
                    top_end = top_start + span
                    bottom_end = bottom_start + span

                    # === Build figure ===
                    fig = make_subplots(
                        rows=2, cols=1, shared_xaxes=False, vertical_spacing=0.05,
                        subplot_titles=(f"Anomalies in {year1}", f"Anomalies in {year2}")
                    )

                    # --- helper: anomaly scatter
                    def anomaly_trace(df, year, color):
                        return go.Scattergl(
                            x=df["log distance [m]"],
                            y=df["clock orientation"],
                            mode="markers",
                            marker=dict(size=6, color=color),
                            name=f"{year} anomalies",
                            customdata=np.stack([
                                df.get("length [mm]", pd.Series([None]*len(df))),
                                df.get("width [mm]", pd.Series([None]*len(df))),
                                df.get("depth [%]", pd.Series([None]*len(df)))
                            ], axis=-1),
                            hovertemplate=(
                                "Distance: %{x:.2f} m<br>"
                                "Orientation: %{y:.1f}°<br>"
                                "Length: %{customdata[0]:.2f} mm<br>"
                                "Width: %{customdata[1]:.2f} mm<br>"
                                "Depth: %{customdata[2]} %<extra></extra>"
                            )
                        )

                    # --- helper: weld line scatter
                    def weld_trace(welds):
                        weld_x, weld_y = [], []
                        for w in welds:
                            weld_x.extend([w, w, None])   # vertical line
                            weld_y.extend([0, 360, None]) # full Y
                        return go.Scattergl(
                            x=weld_x,
                            y=weld_y,
                            mode="lines",
                            line=dict(color="green", width=1, dash="dash"),
                            name="Welds",
                            hoverinfo="skip"
                        )

                    # Add top panel traces
                    fig.add_trace(anomaly_trace(anomalies1, year1, "blue"), row=1, col=1)
                    if len(welds1) > 0:
                        fig.add_trace(weld_trace(welds1), row=1, col=1)

                    # Add bottom panel traces
                    fig.add_trace(anomaly_trace(anomalies2, year2, "red"), row=2, col=1)
                    if len(welds2) > 0:
                        fig.add_trace(weld_trace(welds2), row=2, col=1)

                    # === Layout tweaks ===
                    fig.update_layout(
                        height=750,
                        hovermode="closest",
                        showlegend=False
                    )

                    # Apply independent but synced ranges
                    fig.update_xaxes(title_text="", range=[top_start, top_end], row=1, col=1)
                    fig.update_xaxes(title_text="Log Distance [m]", range=[bottom_start, bottom_end], row=2, col=1)
                    fig.update_yaxes(title_text="Clock Orientation (deg)", range=[0, 360], row=1, col=1)
                    fig.update_yaxes(title_text="Clock Orientation (deg)", range=[0, 360], row=2, col=1)

                    st.plotly_chart(fig, use_container_width=True)
            
            with tab7:
                st.header("Corrosion Growth Rate (CGR) Validation")

                # --- Matching source selector (like Tab4) ---
                if "defect_matching_results_siamese" not in st.session_state:
                    st.warning("⚠️ Please run Siamese matching in Tab3 first.")
                    st.stop()

                sources = ["Siamese"]
                if "defect_matching_results_rule" in st.session_state and st.session_state["defect_matching_results_rule"]:
                    sources.append("Rule-based")

                # Remember previous choice, default to Siamese
                default_index = 0
                if st.session_state.get("tab7_source") == "Rule-based" and "Rule-based" in sources:
                    default_index = sources.index("Rule-based")

                method = st.radio("Select matching method", sources, index=default_index, key="tab7_source")

                if method == "Siamese":
                    matched_df, _ = st.session_state["defect_matching_results_siamese"]
                else:
                    matched_df, _ = st.session_state["defect_matching_results_rule"]

                if matched_df is None or matched_df.empty:
                    st.info(f"No {method} matches found across uploaded years.")
                    st.stop()

                # --- Year selection ---
                years = sorted(historical_data.keys())
                if len(years) < 3:
                    st.warning("Please upload at least 3 years of data for validation.")
                    st.stop()

                c1, c2, c3 = st.columns(3)
                with c1:
                    year1 = st.selectbox("ILI1 (baseline)", years, index=0, key="tab7_y1")
                with c2:
                    year2 = st.selectbox("ILI2 (reference)", years, index=1, key="tab7_y2")
                with c3:
                    year3 = st.selectbox("ILI3 (validation)", years, index=2, key="tab7_y3")

                # --- Single tolerance (%) ---
                tol_pct = st.slider("Tolerance (%)", min_value=1, max_value=50, value=10, step=1)

                # --- Select columns ---
                dist_col = "Distance2" if "Distance2" in matched_df.columns else "Distance1"
                d1_col, d2_col = "Depth1", "Depth2"

                # --- Years check ---
                try:
                    y1i, y2i, y3i = int(str(year1)), int(str(year2)), int(str(year3))
                except Exception:
                    st.error("Year labels must be numeric (e.g., 2014, 2020, 2025).")
                    st.stop()
                if not (y1i < y2i < y3i):
                    st.warning("Select years in increasing order: ILI1 < ILI2 < ILI3.")
                    st.stop()

                dt12, dt23 = y2i - y1i, y3i - y2i

                # --- Predictions ---
                d1 = pd.to_numeric(matched_df[d1_col], errors="coerce")
                d2 = pd.to_numeric(matched_df[d2_col], errors="coerce")
                ref_dist = pd.to_numeric(matched_df[dist_col], errors="coerce")

                cgr = (d2 - d1) / dt12
                pred_depth3 = d2 + cgr * dt23

                # --- Actual Year3 anomalies ---
                df3 = historical_data[year3].copy()
                if "component/anomaly type" in df3.columns:
                    df3 = df3[df3["component/anomaly type"].str.contains("anomaly", case=False, na=False)]

                x3_col = "log distance [m]"
                depth3_col = "depth [%]"
                if x3_col not in df3.columns or depth3_col not in df3.columns:
                    st.error(f"Validation dataset {year3} missing distance or depth columns.")
                    st.stop()

                df3[x3_col] = pd.to_numeric(df3[x3_col], errors="coerce")
                df3[depth3_col] = pd.to_numeric(df3[depth3_col], errors="coerce")
                df3 = df3.dropna(subset=[x3_col, depth3_col])

                # --- Determine min actual reportable depth ---
                min_actual_depth = df3[depth3_col].min()

                # --- Filter predictions below min actual depth ---
                valid_mask = pred_depth3 >= min_actual_depth
                ref_dist = ref_dist[valid_mask]
                pred_depth3 = pred_depth3[valid_mask]

                # --- Convert tolerance to actual values ---
                pipe_length = df3[x3_col].max() - df3[x3_col].min()
                dist_tol = pipe_length * (tol_pct / 100)
                depth_tol = tol_pct  # directly in %

                # --- Compare ---
                matched_count = 0
                for dist_val, pred_d in zip(ref_dist, pred_depth3):
                    if pd.isna(dist_val) or pd.isna(pred_d):
                        continue
                    near = df3.loc[(df3[x3_col] - dist_val).abs() <= dist_tol]
                    if not near.empty and (near[depth3_col] - pred_d).abs().min() <= depth_tol:
                        matched_count += 1

                total_pred = len(ref_dist.dropna())
                capture_rate = matched_count / total_pred if total_pred > 0 else 0

                # --- Show metric ---
                st.subheader("Capture Rate")
                st.metric("Matched Defects (%)", f"{capture_rate:.2%}")

                # --- Chart ---
                fig = go.Figure()

                # Predictions (o markers)
                fig.add_trace(go.Scattergl(
                    x=ref_dist, y=pred_depth3,
                    mode="markers",
                    marker=dict(color="orange", size=8, symbol="circle"),
                    name=f"Predicted {year3} (o)",
                    hovertemplate="Distance: %{x:.2f} m<br>Predicted Depth: %{y:.1f}%<extra></extra>"
                ))

                # Actual (x markers)
                fig.add_trace(go.Scattergl(
                    x=df3[x3_col], y=df3[depth3_col],
                    mode="markers",
                    marker=dict(color="blue", size=8, symbol="x"),
                    name=f"Actual {year3} (x)",
                    hovertemplate="Distance: %{x:.2f} m<br>Actual Depth: %{y:.1f}%<extra></extra>"
                ))

                fig.update_layout(
                    xaxis_title="Log Distance [m]",
                    yaxis_title="Depth [%]",
                    height=640,
                    legend_title="Series"
                )

                st.plotly_chart(fig, use_container_width=True)




        else:
            st.warning("Please upload at least two Excel files to enable comparative analysis.")
            
    except Exception as e:
        st.error(f"An error occurred: {str(e)}")
        st.error("Please check your data format and try again.")
else:
    # Welcome screen when no files are uploaded
    st.write("## 👋 Welcome to the Inline Inspection App!")
    st.write("""
    This application helps analyze pipe sensor data across different years to:
    - Detect and visualize outliers using machine learning
    - Compare weld marking across years
    - Perform corrosion rate analysis using linear regression and machine learning
    - Perform Burst Pressure and Thinning Analysis to calculate life time remaining
    - Generate comprehensive visual reports
    
    ### Getting Started
    1. Upload Excel files containing pipe sensor data from the sidebar
    2. Each file should represent a different year of data
    3. File names should include the year (e.g., "PipeSensor2022.xlsx")
    4. Required columns: "log distance [m]", "component/anomaly type", "clock orientation"
    """)
    
    # Display example data format
    st.subheader("Expected Data Format")
    example_data = pd.DataFrame({
        "log distance [m]": [10.5, 15.2, 20.7, 25.3],
        "component/anomaly type": ["weld", "dent", "weld", "corrosion"],
        "clock orientation": ["3:00", "6:30", "12:00", "9:15"]
    })
    st.dataframe(example_data)

# --- Footer
st.markdown("""<hr style="margin-top: 50px;">""", unsafe_allow_html=True)
st.markdown("""
    <div style='text-align: center; font-size: 14px; color: black;'>
        © 2025 Tim Asset Integrity PHKT | Version 2.5 | Built with ❤️ using Streamlit
    </div>
""", unsafe_allow_html=True)