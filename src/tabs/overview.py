import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from src.utils import mm_to_deg

def show_overview_tab(historical_data, inside_diameter_mm):
    st.header("Uploaded Files Summary")
    st.write("This tab provides a summary of the uploaded files, including basic statistics and the distribution of anomaly types. It also displays a scatter plot of the anomaly distribution for each year.")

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

    # Determine the global min/max for distance across all years
    all_distances = []
    for df in historical_data.values():
        all_distances.extend(df["log distance [m]"].dropna().tolist())
    if all_distances:
        min_distance = float(np.nanmin(all_distances))
        max_distance = float(np.nanmax(all_distances))
    else:
        min_distance, max_distance = 0.0, 1.0

    # Add Go to Distance UI
    with st.form(key="zoom_form"):
        col1, col2, col3 = st.columns([3, 1, 1])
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

        # Get weld positions for this year
        weld_positions = df[df["component/anomaly type"].str.lower().str.contains("weld", na=False)]["log distance [m]"].dropna().unique()

        # Add rectangles for each anomaly
        shapes = []

        #scatter plot loop
        fig.update_layout(
            title=f"Anomaly Distribution in {year}",
            xaxis_title="Log Distance (m)",
            yaxis_title="Clock Orientation (deg)",
            shapes=shapes,
            showlegend=False,
            hovermode='closest',
            xaxis=dict(
                showspikes=True,
                spikemode='across',
                spikesnap='cursor',
                showline=True,
                spikethickness=1,
                spikecolor="black"
            ),
            yaxis=dict(
                showspikes=True,
                spikemode='across',
                spikesnap='cursor',
                showline=True,
                spikethickness=1,
                spikecolor="black"
            ),
            hoverlabel=dict(bgcolor="white", font_size=12)
        )

        # Fast approach - limit number of welds and remove annotations
        if len(weld_positions) > 30:
            # Sample evenly spaced welds
            indices = np.linspace(0, len(weld_positions)-1, 30, dtype=int)
            weld_positions = weld_positions[indices]

        # Add vertical lines for welds
        for weld_x in weld_positions:
            fig.add_vline(
                x=weld_x,
                line_width=1,
                line_dash="dash",
                line_color="green",
                annotation_text="Weld",
                #annotation_position="top left"
            )
            progress_bar.progress(len(weld_positions))

        #
        if st.session_state.get("xaxis_range") is not None:
            fig.update_xaxes(range=st.session_state.xaxis_range)
            fig.update_yaxes(range=[ymin, ymax])

        st.plotly_chart(fig, use_container_width=True)

        # Set the x-axis range if Go button is pressed
        if go_button:
            st.session_state.xaxis_range = [goto_distance, goto_distance + zoom_width]

        progress_bar.empty()
