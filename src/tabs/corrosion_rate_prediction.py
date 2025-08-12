import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
from src.utils import run_ml_corrosion_prediction

def show_corrosion_rate_prediction_tab(inside_diameter_mm):
    st.header("ILI Corrosion Rate & Prediction")
    st.write("This tab provides two methods for predicting corrosion rate and future corrosion depth: a linear model and a machine learning model.")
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
                    ["Year1", "Depth1", "Depth1_mm", "Year2", "Depth2", "Depth2_mm", "Corrosion_Rate_mm_per_year"]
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
            st.write("**Remaining Life Calculation:**")
            st.latex(r"\textbf{Remaining Life (years)} = \frac{\text{Pipe Thickness} - \text{Predicted Depth}}{\text{Corrosion Rate (mm/year)}}")

            matched_df["Predicted_Depth_mm"] = matched_df["Depth2_mm"] + matched_df["Corrosion_Rate_mm_per_year"] * (future_year - matched_df["Year2"])

            # Calculate remaining years until 100% wall loss
            matched_df["Remaining_Years"] = (pipe_thickness - matched_df["Predicted_Depth_mm"]) / matched_df["Corrosion_Rate_mm_per_year"]
            matched_df["Remaining_Years"] = matched_df["Remaining_Years"].apply(lambda x: round(x, 1) if x > 0 else 0)

            # Show prediction table
            st.subheader(f"Predicted Corrosion Depth in {future_year} (mm)")
            st.dataframe(
                matched_df[
                    ["Year2", "Depth2_mm", "Corrosion_Rate_mm_per_year", "Predicted_Depth_mm", "Remaining_Years"]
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
        pipe_thickness = st.number_input("Pipe Wall Thickness (mm)", min_value=1.0, value=12.7, step=0.1, key="ml_pipe_thickness")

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
                st.write(f"**Tuned MAE:** {mean_absolute_error(y_test, y_pred):.3f} mm | **Tuned R²:** {r2_score(y_test, y_pred):.3f}")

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
