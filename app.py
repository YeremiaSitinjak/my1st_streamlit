import streamlit as st
import pandas as pd
from src.utils import preprocess_data
from src.tabs.overview import show_overview_tab
from src.tabs.data_analysis import show_data_analysis_tab
from src.tabs.ili_data_matching import show_ili_data_matching_tab
from src.tabs.corrosion_rate_prediction import show_corrosion_rate_prediction_tab
from src.tabs.rbi import show_rbi_tab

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
    with open("assets/styles.css") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)


inject_custom_styles()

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
st.title("Pipeline Integrity Analysis")


# Create sidebar for controls
with st.sidebar:
    st.header("Controls")
    st.info("ℹ️ Upload Excel files containing pipe sensor data from different years.")
    uploaded_files = st.file_uploader("Upload multiple Excel files", 
                                    accept_multiple_files=True, 
                                    type=['xlsx','csv'],
                                    help="Upload one or more Excel or CSV files. Each file should represent a different year of data. The file name should contain the year (e.g., 'PipeData_2022.xlsx').")
    
    contamination = 0.03
    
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
        tab1, tab2, tab3, tab4, tab5= st.tabs([
            "📊 Overview",
            "🔧 Data Analysis", 
            "🔎 ILI Data Matching", 
            "🛡️ ILI Corrosion Rate & Prediction",
            "💡 RBI"
        ])
        
        with tab1:
            show_overview_tab(historical_data, inside_diameter_mm)
        
        if len(historical_data) > 1:
            with tab2:
                show_data_analysis_tab(historical_data)
            with tab3:
                show_ili_data_matching_tab(historical_data, inside_diameter_mm)
            with tab4:
                show_corrosion_rate_prediction_tab(inside_diameter_mm)
            with tab5:
                show_rbi_tab()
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
    <div style='text-align: center; font-size: 14px; color: gray;'>
        © 2025 Tim Asset Integrity PHKT | Version 2.5 | Built with ❤️ using Streamlit
    </div>
""", unsafe_allow_html=True)
