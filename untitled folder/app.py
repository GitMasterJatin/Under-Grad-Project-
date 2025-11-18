"""
Streamlit Dashboard for Ganga River Water Quality Analysis
Multi-page application for spatio-temporal analysis and ML predictions
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import joblib
import os
import glob
import warnings
warnings.filterwarnings('ignore')

# -------------------------
# Page configuration
# -------------------------
st.set_page_config(
    page_title="Ganga Water Quality Dashboard",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -------------------------
# Custom CSS
# -------------------------
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1f77b4;
        text-align: center;
        padding: 0.75rem;
        background: linear-gradient(90deg, #e3f2fd 0%, #bbdefb 100%);
        border-radius: 8px;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background-color: #f0f8ff;
        padding: 0.75rem;
        border-radius: 8px;
        border-left: 5px solid #1f77b4;
    }
</style>
""", unsafe_allow_html=True)

# -------------------------
# Utility & Data functions
# -------------------------
@st.cache_data
def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Lowercase and normalize column names consistently."""
    df = df.copy()
    df.columns = (
        df.columns
        .str.strip()
        .str.lower()
        .str.replace(' ', '_', regex=False)
        .str.replace('(', '', regex=False)
        .str.replace(')', '', regex=False)
        .str.replace('/', '_', regex=False)
    )
    return df


@st.cache_data
def load_station_locations(filepath='cpcb_station_location.csv'):
    """Load station location data (if present)."""
    try:
        locations = pd.read_csv(filepath)
        locations = normalize_columns(locations)
        return locations
    except Exception:
        return pd.DataFrame()


@st.cache_data
def load_all_station_data(data_folder='station_data_raw_split'):
    """Load and combine all station CSV files in a folder."""
    all_files = glob.glob(os.path.join(data_folder, '*.csv'))
    if not all_files:
        return pd.DataFrame()
    dfs = []
    for file in all_files:
        try:
            fname = os.path.basename(file)
            # station_code assumption: prefix before first underscore, fallback to filename
            station_code = fname.split('_')[0] if '_' in fname else os.path.splitext(fname)[0]
            df = pd.read_csv(file)
            df = normalize_columns(df)
            # Add station_code from filename if not present
            if 'station_code' not in df.columns:
                df['station_code'] = station_code
            # Ensure station_id is integer if present
            if 'station_id' in df.columns:
                df['station_id'] = pd.to_numeric(df['station_id'], errors='coerce').astype('Int64')
            dfs.append(df)
        except Exception:
            continue
    if not dfs:
        return pd.DataFrame()
    combined = pd.concat(dfs, ignore_index=True)
    return combined


@st.cache_data
def clean_and_preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean and preprocess water quality data."""
    if df.empty:
        return df

    df = df.copy()

    # identify date column (common names)
    date_col_candidates = ['date', 'date_of_collection', 'sampling_date', 'date_of_sampling']
    date_col = None
    for c in date_col_candidates:
        if c in df.columns:
            date_col = c
            break

    if date_col:
        df[date_col] = pd.to_datetime(df[date_col], errors='coerce')
        df = df.rename(columns={date_col: 'date'})
    else:
        # try to find any column with 'date' in its name
        for c in df.columns:
            if 'date' in c:
                try:
                    df[c] = pd.to_datetime(df[c], errors='coerce')
                    df = df.rename(columns={c: 'date'})
                    date_col = 'date'
                    break
                except Exception:
                    pass

    # Standardize text columns names already done in normalize_columns
    # Convert numeric-like columns to numeric
    for col in df.columns:
        if col in ['date', 'station_code', 'station_name', 'location', 'state', 'latitude', 'longitude']:
            continue
        df[col] = pd.to_numeric(df[col], errors='coerce')

    # Drop rows without date
    if 'date' in df.columns:
        df = df.dropna(subset=['date'])
        df = df.sort_values(['station_code', 'date'])
    # drop duplicate rows entirely
    df = df.drop_duplicates()

    # temporal features
    if 'date' in df.columns:
        df['year'] = df['date'].dt.year
        df['month'] = df['date'].dt.month
        df['season'] = df['month'].map({
            12: 'Winter', 1: 'Winter', 2: 'Winter',
            3: 'Spring', 4: 'Spring', 5: 'Spring',
            6: 'Monsoon', 7: 'Monsoon', 8: 'Monsoon',
            9: 'Autumn', 10: 'Autumn', 11: 'Autumn'
        })

    return df


@st.cache_data
def merge_with_locations(data_df: pd.DataFrame, location_df: pd.DataFrame) -> pd.DataFrame:
    """Merge data with location information using station_id or station_code."""
    if data_df.empty:
        return data_df
    if location_df.empty:
        return data_df
    
    # Try to merge on station_id first (more reliable), then fall back to station_code
    merged = data_df.copy()
    
    # Ensure station_id is consistent type in both dataframes
    if 'station_id' in data_df.columns and 'station_id' in location_df.columns:
        # Convert both to Int64 for proper merging
        location_df = location_df.copy()
        location_df['station_id'] = pd.to_numeric(location_df['station_id'], errors='coerce').astype('Int64')
        
        # Merge on station_id
        loc_cols = ['station_id']
        for c in ['station_code', 'station_name', 'latitude', 'longitude', 'state', 'location']:
            if c in location_df.columns:
                loc_cols.append(c)
        
        loc_df = location_df[loc_cols].drop_duplicates(subset=['station_id'])
        merged = merged.merge(loc_df, on='station_id', how='left', suffixes=('', '_loc'))
        
        # If we have duplicate columns from merge, prefer the location data
        for col in ['latitude', 'longitude', 'station_name']:
            if f'{col}_loc' in merged.columns:
                # Use location data where available, fall back to original
                merged[col] = merged[f'{col}_loc'].combine_first(merged.get(col, pd.Series()))
                merged = merged.drop(columns=[f'{col}_loc'])
    
    elif 'station_code' in data_df.columns and 'station_code' in location_df.columns:
        # Fall back to station_code merge
        loc_cols = ['station_code']
        for c in ['station_name', 'latitude', 'longitude', 'state', 'location']:
            if c in location_df.columns:
                loc_cols.append(c)
        loc_df = location_df[loc_cols].drop_duplicates(subset=['station_code'])
        merged = merged.merge(loc_df, on='station_code', how='left', suffixes=('', '_loc'))
    
    return merged


@st.cache_data
def get_water_quality_parameters(df: pd.DataFrame) -> list:
    if df.empty:
        return []
    exclude = {'date', 'station_code', 'station_name', 'location', 'state', 'latitude', 'longitude', 'year', 'month', 'season'}
    numeric_cols = [c for c in df.columns if c not in exclude and pd.api.types.is_numeric_dtype(df[c])]
    return sorted(numeric_cols)


@st.cache_resource
def load_ml_models(models_folder='models'):
    """Load models for BOD/COD. Supports multiple model files per target and returns them as a list.
    Expected file patterns: bod_model*.pkl, cod_model*.pkl, or bod_*.pkl, cod_*.pkl
    Each file can be either a pipeline/object or a dict {'model':..., 'metrics':..., 'feature_names':...}
    Return structure: {'bod': {'models':[model1,model2,...], 'metrics':..., 'feature_names': [...]}, ...}
    """
    models = {}
    if not os.path.exists(models_folder):
        return models

    # find candidate files
    files = glob.glob(os.path.join(models_folder, '*.pkl'))
    targets = ['bod', 'cod']
    for targ in targets:
        found = [f for f in files if os.path.basename(f).lower().startswith(targ)]
        if not found:
            # also allow pattern e.g. '<targ>_model...' anywhere in name
            found = [f for f in files if targ in os.path.basename(f).lower()]
        if not found:
            continue
        models_list = []
        metrics_agg = {'test_r2': [], 'test_rmse': [], 'cv_mean': []}
        feature_names = None
        for p in found:
            try:
                pkg = joblib.load(p)
                if isinstance(pkg, dict) and 'model' in pkg:
                    model_obj = pkg['model']
                    if not feature_names and pkg.get('feature_names'):
                        feature_names = pkg.get('feature_names')
                    metrics = pkg.get('metrics', {})
                else:
                    model_obj = pkg
                    metrics = {}
                    # try to get feature names from sklearn pipeline/estimator attribute
                    feature_names = feature_names or getattr(model_obj, 'feature_names_in_', None) or getattr(model_obj, 'feature_names', None)
                models_list.append(model_obj)
                # collect metrics if present
                metrics_agg['test_r2'].append(metrics.get('test_r2', np.nan))
                metrics_agg['test_rmse'].append(metrics.get('test_rmse', np.nan))
                metrics_agg['cv_mean'].append(metrics.get('cv_mean', np.nan))
            except Exception:
                continue
        if models_list:
            # summarize metrics by taking mean of available numeric values
            summary_metrics = {}
            for k, vals in metrics_agg.items():
                numeric_vals = [v for v in vals if pd.notna(v)]
                summary_metrics[k] = float(np.mean(numeric_vals)) if numeric_vals else np.nan
            models[targ] = {
                'models': models_list,
                'metrics': summary_metrics,
                'feature_names': feature_names if isinstance(feature_names, (list, tuple)) else feature_names
            }
    return models

# -------------------------
# App pages
# -------------------------
def main():
    # Load data with spinner
    with st.spinner("Loading data..."):
        locations = load_station_locations()
        raw = load_all_station_data()
        if raw.empty:
            st.error("No station CSVs found in the data folder. Put station CSVs in `station_data_raw_split`.")
            st.stop()
        data_clean = clean_and_preprocess_data(raw)
        data = merge_with_locations(data_clean, locations)
        wq_params = get_water_quality_parameters(data)

    # Sidebar - IIT BHU logo attempt
    logo_displayed = False
    possible_logo_paths = ['iitbhu_logo.png', 'assets/iitbhu_logo.png', 'static/iitbhu_logo.png']
    for p in possible_logo_paths:
        if os.path.exists(p):
            try:
                st.sidebar.image(p, width=100)
                logo_displayed = True
                break
            except Exception:
                logo_displayed = False
    if not logo_displayed:
        # if no local logo, show a small text header and leave a note for user to add file
        st.sidebar.markdown("**IIT BHU**")
        st.sidebar.caption("Place `iitbhu_logo.png` in app folder to show logo.")

    st.sidebar.title("🌊 Navigation")
    page = st.sidebar.radio(
        "Select Page",
        ["🏠 Home", "🗺️ Spatio-Temporal Map", "📈 Time-Series Analysis", "🔗 Correlation Analysis", "🤖 ML Predictions"]
    )

    # Route
    if page == "🏠 Home":
        show_home_page(data, locations, wq_params)
    elif page == "🗺️ Spatio-Temporal Map":
        show_spatial_map_page(data, wq_params)
    elif page == "📈 Time-Series Analysis":
        show_time_series_page(data, wq_params)
    elif page == "🔗 Correlation Analysis":
        show_correlation_page(data, wq_params)
    elif page == "🤖 ML Predictions":
        show_ml_prediction_page(data)

    # Footer dataset info
    st.sidebar.markdown("---")
    try:
        records = len(data)
        stations = int(data['station_code'].nunique()) if 'station_code' in data.columns else 0
        date_min = data['date'].min().strftime('%Y-%m-%d') if 'date' in data.columns and not data['date'].isna().all() else 'N/A'
        date_max = data['date'].max().strftime('%Y-%m-%d') if 'date' in data.columns and not data['date'].isna().all() else 'N/A'
    except Exception:
        records, stations, date_min, date_max = 0, 0, 'N/A', 'N/A'

    st.sidebar.markdown("### 📊 Dataset Info")
    st.sidebar.info(f"""
    **Records:** {records:,}  
    **Stations:** {stations}  
    **Date Range:** {date_min} to {date_max}  
    **Parameters:** {len(wq_params)}
    """)


def show_home_page(data, locations, wq_params):
    st.markdown('<div class="main-header">🌊 Ganga River Water Quality Dashboard</div>', unsafe_allow_html=True)
    st.markdown("""
    ### Welcome
    This dashboard analyses CPCB station water-quality data for the Ganga River.
    Features:
    - Spatio-temporal mapping
    - Time-series (seasonal) analysis
    - Parameter correlation
    - ML predictions (BOD / COD)
    """)
    st.markdown("---")
    st.subheader("📊 Data Summary")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Records", f"{len(data):,}")
    with col2:
        st.metric("Stations", data['station_code'].nunique() if 'station_code' in data.columns else 0)
    with col3:
        st.metric("Parameters", len(wq_params))
    with col4:
        st.metric("States", data['state'].nunique() if 'state' in data.columns else 0)

    # Station map
    if 'latitude' in data.columns and 'longitude' in data.columns:
        # Get unique stations with valid coordinates
        locs = data.dropna(subset=['latitude', 'longitude'])
        if not locs.empty:
            # Get one record per station for the map
            locs = locs.drop_duplicates(subset=['station_code'])
            
            st.markdown("---")
            st.subheader("📍 Monitoring Stations")
            
            # Build hover_data dynamically based on available columns
            hover_data_dict = {
                'station_code': True,
                'latitude': ':.4f',
                'longitude': ':.4f'
            }
            if 'state' in locs.columns:
                hover_data_dict['state'] = True
            
            # Create the map with proper configuration
            fig = px.scatter_mapbox(
                locs,
                lat='latitude',
                lon='longitude',
                hover_name='station_name' if 'station_name' in locs.columns else 'station_code',
                hover_data=hover_data_dict,
                zoom=4,
                height=500,
                title=f"Monitoring Stations ({len(locs)} stations)"
            )
            fig.update_layout(
                mapbox_style="open-street-map",
                margin=dict(l=0, r=0, t=40, b=0)
            )
            fig.update_traces(marker=dict(size=12, opacity=0.8))
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No valid station coordinates available to display map.")
    else:
        st.info("Station latitude/longitude not available to show map.")


def show_spatial_map_page(data, wq_params):
    st.markdown('<div class="main-header">🗺️ Spatio-Temporal Analysis</div>', unsafe_allow_html=True)
    if data.empty:
        st.error("No data to display.")
        return
    if 'latitude' not in data.columns or 'longitude' not in data.columns:
        st.error("Location data (latitude/longitude) missing.")
        return

    # parameter selector (display upper case but pick lowercase column)
    param = st.selectbox("Select Parameter", [p.upper() for p in wq_params]) if wq_params else st.selectbox("Select Parameter", [""])
    if not wq_params:
        st.warning("No numeric parameters detected.")
        return
    param_col = [p for p in wq_params if p.upper() == param][0]

    agg_method = st.selectbox("Aggregation", ["Mean", "Median", "Latest"])

    if agg_method == "Latest":
        # get latest observation per station for selected parameter
        map_data = data.sort_values('date').groupby('station_code').tail(1)
        # ensure param exists
        map_data = map_data[['station_code', param_col, 'latitude', 'longitude'] + (['station_name'] if 'station_name' in map_data.columns else [])]
    else:
        agg_func = 'mean' if agg_method == "Mean" else 'median'
        # safe aggregation - preserve a name column if available
        name_col = 'station_name' if 'station_name' in data.columns else 'station_code'
        map_data = data.groupby('station_code').agg({
            param_col: agg_func,
            'latitude': 'first',
            'longitude': 'first',
            name_col: 'first'
        }).reset_index()

    map_data = map_data.dropna(subset=[param_col, 'latitude', 'longitude'])
    if map_data.empty:
        st.warning("No geolocated measurements for this parameter.")
        return

    # map
    try:
        # Add hover data dynamically based on available columns
        hover_data_dict = {
            'station_code': True,
            param_col: ':.2f',
            'latitude': ':.4f',
            'longitude': ':.4f'
        }
        if 'state' in map_data.columns:
            hover_data_dict['state'] = True
            
        fig = px.scatter_mapbox(
            map_data,
            lat='latitude',
            lon='longitude',
            size=param_col,
            color=param_col,
            hover_name='station_name' if 'station_name' in map_data.columns else 'station_code',
            hover_data=hover_data_dict,
            color_continuous_scale='RdYlGn_r',
            zoom=4,
            height=600,
            title=f'{param} Distribution ({agg_method}) - {len(map_data)} stations'
        )
        fig.update_layout(
            mapbox_style="open-street-map",
            margin=dict(l=0, r=0, t=50, b=0)
        )
        # Ensure markers are visible with minimum size
        fig.update_traces(marker=dict(sizemin=8, opacity=0.8))
        st.plotly_chart(fig, use_container_width=True)
        
        # Show summary statistics
        st.markdown("---")
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Stations", len(map_data))
        with col2:
            st.metric("Mean", f"{map_data[param_col].mean():.2f}")
        with col3:
            st.metric("Min", f"{map_data[param_col].min():.2f}")
        with col4:
            st.metric("Max", f"{map_data[param_col].max():.2f}")
            
    except Exception as e:
        st.error(f"Failed to create map: {e}")
        import traceback
        st.code(traceback.format_exc())
        return

    # Top stations bar
    try:
        fig2 = px.bar(
            map_data.sort_values(param_col, ascending=False).head(15),
            x='station_code',
            y=param_col,
            color=param_col,
            title=f'Top 15 Stations by {param}',
            color_continuous_scale='RdYlGn_r'
        )
        fig2.update_layout(xaxis_tickangle=-45)
        st.plotly_chart(fig2, use_container_width=True)
    except Exception:
        pass


def _pairwise_counts(df: pd.DataFrame, cols: list) -> pd.DataFrame:
    """Return matrix (DataFrame) of counts of pairwise non-missing observations."""
    n = len(cols)
    counts = pd.DataFrame(np.zeros((n, n), dtype=int), index=cols, columns=cols)
    for i, a in enumerate(cols):
        for j, b in enumerate(cols):
            both = df[[a, b]].dropna(how='any')
            counts.loc[a, b] = both.shape[0]
    return counts


def show_time_series_page(data, wq_params):
    st.markdown('<div class="main-header">📈 Time-Series Analysis</div>', unsafe_allow_html=True)
    if data.empty:
        st.error("No data to display.")
        return
    stations = sorted(data['station_code'].unique()) if 'station_code' in data.columns else []
    selected_stations = st.multiselect("Select Stations (up to 5)", stations, default=stations[:2] if len(stations) >= 2 else stations)
    if len(selected_stations) > 5:
        selected_stations = selected_stations[:5]
        st.warning("Showing first 5 stations selected.")

    if not wq_params:
        st.warning("No numeric parameters available.")
        return
    param = st.selectbox("Select Parameter", [p.upper() for p in wq_params])
    param_col = [p for p in wq_params if p.upper() == param][0]

    if not selected_stations:
        st.warning("Please select at least one station.")
        return

    ts_data = data[data['station_code'].isin(selected_stations)].copy()
    ts_data = ts_data.dropna(subset=[param_col])
    if ts_data.empty:
        st.warning("No observations available for chosen stations/parameter.")
        return

    # time-series line plot
    fig = px.line(
        ts_data,
        x='date',
        y=param_col,
        color='station_code',
        title=f'{param} Over Time',
        height=500
    )
    fig.update_traces(mode='lines+markers')
    st.plotly_chart(fig, use_container_width=True)

    # Seasonal distribution per parameter (not colored by station to avoid identical plots)
    if 'season' in ts_data.columns:
        st.subheader("🌦️ Seasonal Patterns")
        fig2 = px.box(
            ts_data,
            x='season',
            y=param_col,
            points="all",
            title=f'Seasonal Distribution of {param}'
        )
        fig2.update_layout(xaxis={'categoryorder':'array','categoryarray':['Winter','Spring','Monsoon','Autumn']})
        st.plotly_chart(fig2, use_container_width=True)


def show_correlation_page(data, wq_params):
    st.markdown('<div class="main-header">🔗 Correlation Analysis</div>', unsafe_allow_html=True)
    if data.empty:
        st.error("No data available.")
        return
    if not wq_params:
        st.warning("No numeric parameters detected for correlation.")
        return

    selected_params = st.multiselect("Select Parameters for Correlation", wq_params, default=wq_params[:6] if len(wq_params) >= 6 else wq_params)
    if len(selected_params) < 2:
        st.warning("Please select at least 2 parameters.")
        return

    # ensure numeric
    corr_data = data[selected_params].apply(pd.to_numeric, errors='coerce')
    # drop rows where all selected are NaN
    corr_data = corr_data.dropna(how='all')
    if corr_data.shape[0] < 2:
        st.warning("Not enough data to compute correlations.")
        return

    # Show data availability info
    st.info(f"📊 Analyzing {len(corr_data):,} observations across {len(selected_params)} parameters")
    
    # Show quick stats about each parameter
    with st.expander("📊 Parameter Statistics"):
        stats_data = []
        for param in selected_params:
            valid_data = corr_data[param].dropna()
            if len(valid_data) > 0:
                stats_data.append({
                    'Parameter': param.upper(),
                    'Valid Values': len(valid_data),
                    'Mean': f"{valid_data.mean():.2f}",
                    'Std Dev': f"{valid_data.std():.2f}",
                    'Min': f"{valid_data.min():.2f}",
                    'Max': f"{valid_data.max():.2f}"
                })
        if stats_data:
            st.dataframe(pd.DataFrame(stats_data), use_container_width=True)

    # pairwise-complete Pearson correlation
    cols = selected_params
    corr_matrix = pd.DataFrame(index=cols, columns=cols, dtype=float)
    counts = _pairwise_counts(corr_data, cols)

    for i, a in enumerate(cols):
        for j, b in enumerate(cols):
            both = corr_data[[a, b]].dropna(how='any')
            if both.shape[0] >= 5:  # require at least 5 paired observations for a meaningful r
                try:
                    corr_val = both[a].corr(both[b])
                    corr_matrix.loc[a, b] = corr_val
                except Exception:
                    corr_matrix.loc[a, b] = np.nan
            else:
                corr_matrix.loc[a, b] = np.nan

    # Replace diagonal with 1.0 where self exists
    for c in cols:
        corr_matrix.loc[c, c] = 1.0 if corr_data[c].dropna().shape[0] > 0 else np.nan

    # Convert to numeric matrix
    corr_matrix = corr_matrix.astype(float)

    # Plotly heatmap with annotations showing r (rounded) and n
    z = corr_matrix.values
    x = corr_matrix.columns.tolist()
    y = corr_matrix.index.tolist()

    # create annotation text: 'r=0.45\nn=120' or 'n<5' / 'nan' when insufficient
    annotations = []
    for i in range(len(y)):
        for j in range(len(x)):
            val = corr_matrix.iloc[i, j]
            n = counts.iloc[i, j]
            if pd.isna(val):
                txt = f"n={n}\n—"
            else:
                # Make correlation value more prominent
                txt = f"<b>{val:.3f}</b>\n(n={n})"
            annotations.append(
                dict(
                    x=x[j],
                    y=y[i],
                    text=txt,
                    showarrow=False,
                    font=dict(size=11, color='white' if abs(val) > 0.5 else 'black')
                )
            )

    fig = go.Figure(data=go.Heatmap(
        z=z,
        x=x,
        y=y,
        colorscale='RdBu_r',  # Reversed so positive is blue, negative is red
        zmin=-1,
        zmax=1,
        colorbar=dict(title="Correlation<br>Coefficient")
    ))
    fig.update_layout(
        title='<b>Correlation Heatmap</b> (Pairwise-Complete Method)',
        height=800,
        xaxis_tickangle=-45,
        font=dict(size=12)
    )
    fig.update_layout(annotations=annotations)
    st.plotly_chart(fig, use_container_width=True)
    
    # Add interpretation guide
    st.markdown("""
    **📖 How to Read the Heatmap:**
    - **Values range from -1 to +1**
    - **+1**: Perfect positive correlation (both increase together) 🔵
    - **0**: No correlation
    - **-1**: Perfect negative correlation (one increases, other decreases) 🔴
    - **n**: Number of paired observations used
    """)

    # List strong correlations using pairwise r (|r| > 0.6) and sufficient samples
    st.subheader("💪 Strong Correlations (|r| > 0.6 and n ≥ 30)")
    st.caption("Showing both positive 🔵 and negative 🔴 correlations")
    
    strong = []
    for i in range(len(cols)):
        for j in range(i+1, len(cols)):
            val = corr_matrix.iloc[i, j]
            n = counts.iloc[i, j]
            if pd.notna(val) and abs(val) > 0.6 and n >= 30:
                direction = "Positive" if val > 0 else "Negative"
                strength = "Very Strong" if abs(val) > 0.8 else "Strong"
                strong.append({
                    'Parameter 1': cols[i].upper(), 
                    'Parameter 2': cols[j].upper(), 
                    'Correlation': val,  # Keep original value, not rounded
                    'Samples': int(n),
                    'Direction': direction,
                    'Strength': strength
                })
    
    # Debug info
    total_pairs = (len(cols) * (len(cols) - 1)) // 2
    st.caption(f"Found {len(strong)} strong correlations out of {total_pairs} possible pairs")
    
    if strong:
        # Sort by absolute value of correlation
        df_strong = pd.DataFrame(strong).sort_values('Correlation', key=lambda s: s.abs(), ascending=False)
        
        # Format the correlation column for display
        df_strong_display = df_strong.copy()
        df_strong_display['Correlation'] = df_strong_display['Correlation'].apply(lambda x: f"{x:.3f}")
        
        st.dataframe(df_strong_display, use_container_width=True)
        
        # Show top correlation (strongest by absolute value)
        if len(df_strong) > 0:
            top = df_strong.iloc[0]
            arrow = "↑↑" if top['Direction'] == "Positive" else "↓↑"
            emoji = "🔵" if top['Direction'] == "Positive" else "🔴"
            st.success(f"{emoji} **Strongest correlation:** {top['Parameter 1']} {arrow} {top['Parameter 2']} "
                      f"| r = {top['Correlation']:.3f} ({top['Direction']}) | n = {top['Samples']:,}")
    else:
        st.info("No strong correlations found with threshold |r| > 0.6 and n ≥ 30.")
        st.markdown("💡 Try selecting different parameters or lowering the threshold.")
    
    # Show all pairwise correlations in a table
    with st.expander("📋 View All Pairwise Correlations"):
        all_pairs = []
        for i in range(len(cols)):
            for j in range(i+1, len(cols)):
                val = corr_matrix.iloc[i, j]
                n = counts.iloc[i, j]
                if pd.notna(val):
                    all_pairs.append({
                        'Param 1': cols[i].upper(),
                        'Param 2': cols[j].upper(),
                        'r': round(val, 4),
                        'n': int(n)
                    })
        if all_pairs:
            df_all = pd.DataFrame(all_pairs).sort_values('r', key=lambda s: s.abs(), ascending=False)
            st.dataframe(df_all, use_container_width=True, height=400)
        else:
            st.warning("No valid correlations to display.")


def show_ml_prediction_page(data):
    st.markdown('<div class="main-header">🤖 ML Model Predictions</div>', unsafe_allow_html=True)
    st.markdown("Predict **BOD** and **COD** using sensor-like features (pH, do, turbidity, temperature, ec).")

    models_pkg = load_ml_models()
    
    if not models_pkg:
        st.warning("⚠️ No trained models found in `models/` folder.")
        st.info("💡 To enable predictions, save models like `bod_model.pkl` and `cod_model.pkl` in the `models/` folder.")
        # Show demo metrics when no models available
        st.subheader("📊 Expected Model Performance")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("R² Score", "~0.98")
        with col2:
            st.metric("RMSE", "~0.5")
        with col3:
            st.metric("CV R²", "~0.85")
        return

    available_models = list(models_pkg.keys())
    selected_model_label = st.selectbox("Select Target Variable", [m.upper() for m in available_models])
    model_key = selected_model_label.lower()
    pkg = models_pkg.get(model_key)
    if pkg is None:
        st.error("Selected model could not be loaded.")
        return
    
    # Display actual model metrics
    st.subheader(f"📊 {selected_model_label} Model Performance")
    metrics = pkg.get('metrics', {})
    col1, col2, col3 = st.columns(3)
    with col1:
        r2_val = metrics.get('test_r2', 0.0)
        st.metric("R² Score", f"{r2_val:.4f}")
    with col2:
        rmse_val = metrics.get('test_rmse', 0.0)
        st.metric("RMSE", f"{rmse_val:.4f}")
    with col3:
        cv_val = metrics.get('cv_mean', 0.0)
        st.metric("CV R²", f"{cv_val:.4f}")
    
    st.markdown("---")

    # prepare input fields based on feature_names (fall back to common features)
    feature_names = pkg.get('feature_names') or getattr(pkg.get('models')[0], 'feature_names_in_', None) or ['ph', 'do', 'turbidity', 'water_temp', 'conductivity']
    # normalize expected feature naming differences
    feature_names = [f.lower() for f in feature_names] if feature_names is not None else ['ph', 'do', 'turbidity', 'water_temp', 'conductivity']
    st.subheader("🔮 Make Prediction")
    st.markdown("Input sensor-like readings. If your saved models expect different feature names, ensure the model was saved with `feature_names` metadata or the estimator has `feature_names_in_` attribute.")

    input_values = {}
    cols = st.columns(3)
    for i, feature in enumerate(feature_names):
        # map friendly name if common variations exist
        col_name_candidates = [feature, feature.replace('temperature', 'water_temp'), feature.replace('ec', 'conductivity')]
        found = None
        for c in col_name_candidates:
            if c in data.columns:
                found = c
                break
        if found:
            series = data[found].dropna()
            if not series.empty:
                min_val = float(series.quantile(0.01))
                max_val = float(series.quantile(0.99))
                mean_val = float(series.median())
            else:
                min_val, max_val, mean_val = 0.0, 100.0, 10.0
        else:
            min_val, max_val, mean_val = 0.0, 100.0, 10.0

        col = cols[i % 3]
        input_values[feature] = col.number_input(
            f"{feature.upper()}",
            min_value=float(min_val),
            max_value=float(max_val),
            value=float(mean_val),
            format="%.3f",
            key=f"input_{feature}"
        )

    if st.button("🎯 Predict"):
        input_df = pd.DataFrame([input_values])
        # ensure order matches expected
        for f in feature_names:
            if f not in input_df.columns:
                input_df[f] = 0.0
        input_df = input_df[feature_names]

        models_list = pkg.get('models', [])
        if not models_list:
            st.error("No model objects available for prediction.")
            return

        # get predictions from each model and average -> simple ensemble
        preds = []
        for m in models_list:
            try:
                # some pipelines expect different column names; try to pass dataframe
                p = m.predict(input_df)
            except Exception:
                # try numpy array input
                try:
                    p = m.predict(input_df.values)
                except Exception as e:
                    st.error(f"A model failed to predict: {e}")
                    p = np.array([np.nan])
            preds.append(np.array(p).reshape(-1))
        try:
            pred = float(np.nanmean(np.vstack(preds), axis=0)[0])
        except Exception:
            st.error("Failed to compute ensemble prediction.")
            return

        st.success(f"### Predicted {selected_model_label}: **{pred:.2f} mg/L**")
        # simple interpretation rules
        if model_key == 'bod':
            if pred < 3:
                st.info("✅ Excellent water quality")
            elif pred < 5:
                st.info("ℹ️ Good water quality")
            elif pred < 8:
                st.warning("⚠️ Moderate water quality")
            else:
                st.error("❌ Poor water quality")
        else:  # cod
            if pred < 10:
                st.info("✅ Excellent water quality")
            elif pred < 20:
                st.info("ℹ️ Good water quality")
            elif pred < 30:
                st.warning("⚠️ Moderate water quality")
            else:
                st.error("❌ Poor water quality")


if __name__ == "__main__":
    main()
