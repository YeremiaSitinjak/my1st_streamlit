import streamlit as st
import pandas as pd
import numpy as np
import io
import plotly.express as px
import plotly.graph_objects as go
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from src.utils import (
    cached_rule_based_defect_matching,
    mm_to_deg,
)

def show_ili_data_matching_tab(historical_data, inside_diameter_mm):
    st.header("ILI Data Matching")
    st.write("This tab provides two methods for matching defects across different years: a rule-based approach and a Siamese-like approach.")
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

            if run_matching or st.session_state.get('defect_matching_results_rule') is not None:
                if run_matching:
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
                    all_anomalies["width [mm]"] = pd.to_numeric(all_anomalies["width [mm]"], errors="coerce")
                    all_anomalies["length [mm]"] = pd.to_numeric(all_anomalies["length [mm]"], errors="coerce")
                    all_anomalies = all_anomalies.dropna(subset=["width [mm]", "length [mm]", "log distance [m]", "clock orientation"])

                    matched_df, unmatched_df = cached_rule_based_defect_matching(st.session_state.historical_data, defect_tol_pct, pos_tol)
                    st.session_state["defect_matching_results_rule"] = (matched_df, unmatched_df)
                    st.session_state["all_anomalies_rule"] = all_anomalies

                matched_df, unmatched_df = st.session_state["defect_matching_results_rule"]
                all_anomalies = st.session_state["all_anomalies_rule"]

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

        #save to st.state

        st.session_state["defect_matching_results_siamese"] = (matched_df, unmatched_df)

        # 7.1 Plot matched and unmatched defects
        st.write("**Siamese Defect Matching Visualization**")

        fig, ax = plt.subplots(figsize=(12, 8))

        # Plot all defects (matched = green, unmatched = red)
        for _, row in siamese_df.iterrows():
            if pd.isna(row["Distance1"]) or pd.isna(row["Width1"]) or pd.isna(row["Length1"]) or pd.isna(row["Orientation1"]):
                continue

            length_m = row["Length1"] / 1000
            width_deg = mm_to_deg(row["Width1"], inside_diameter_mm)
            x0 = row["Distance1"] - length_m / 2
            y0 = row["Orientation1"] - width_deg / 2

            color = "green" if row["Match Status"] == "Matched" else "red"
            alpha = 0.7 if row["Match Status"] == "Matched" else 0.2

            rect = patches.Rectangle(
                (x0, y0), length_m, width_deg,
                linewidth=1, edgecolor=color, facecolor=color, alpha=alpha
            )
            ax.add_patch(rect)

        # Plot settings
        ax.set_title("All Years Defect Matching (Siamese Similarity)")
        ax.set_xlabel("Log Distance (m)")
        ax.set_ylabel("Clock Orientation (deg)")
        ax.set_xlim(siamese_df["Distance1"].min() - 1, siamese_df["Distance1"].max() + 1)
        ax.set_ylim(0, 360)
        ax.grid(True)

        # Custom legend
        matched_patch = patches.Patch(color="#00CC00", alpha=0.5, label="Matched Defect")
        unmatched_patch = patches.Patch(color="#FF9999", alpha=0.2, label="Unmatched Defect")
        ax.legend(handles=[matched_patch, unmatched_patch])

        # Show in Streamlit
        st.pyplot(fig)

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
