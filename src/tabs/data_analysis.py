import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import matplotlib.pyplot as plt
from src.utils import weld_error_summary

def show_data_analysis_tab(historical_data):
    st.header("Data Analysis")
    st.write("This tab provides a detailed analysis of the uploaded data, including weld position analysis and a debug view of unique anomaly types.")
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
