# app.py
import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
from geopy.geocoders import Nominatim
from geopy.distance import geodesic
from thefuzz import process
from models import EVModels, train_and_save

# ========== THEME & STYLES ==========
st.set_page_config(page_title="EV Locator", page_icon="⚡", layout="wide")

def inject_css(primary="#7C3AED", dark=False):
    bg_grad = "linear-gradient(135deg, #0f172a 0%, #111827 100%)" if dark else "linear-gradient(135deg, #F8FAFC 0%, #ECFEFF 100%)"
    text_color = "#E5E7EB" if dark else "#0f172a"
    subtext_color = "#E5E7EB" if dark else "#0f172a"
    card_bg = "rgba(255,255,255,0.08)" if dark else "rgba(255,255,255,0.7)"
    border = "1px solid rgba(255,255,255,0.12)" if dark else "1px solid rgba(148,163,184,0.25)"
    shadow = "0 10px 30px rgba(0,0,0,0.35)" if dark else "0 10px 25px rgba(2,132,199,0.15)" 
    st.markdown(f"""
    <style>
      :root {{ --primary: {primary}; }}
      .stApp {{ background: {bg_grad}; color: {text_color}; }}
      h1,h2,h3,h4,h5,h6 {{ color: {text_color}; }}
      .hero {{
        padding: 28px 28px;
        border-radius: 18px;
        background: linear-gradient(120deg, var(--primary) 0%, #06b6d4 50%, #22c55e 100%);
        box-shadow: {shadow};
        color: white;
        position: relative;
        overflow: hidden;
      }}
      .hero .badge {{
        display: inline-block;
        background: rgba(255,255,255,0.15);
        padding: 6px 12px;
        border-radius: 999px;
        font-size: 0.85rem;
        margin-bottom: 10px;
        backdrop-filter: blur(6px);
        border: 1px solid rgba(255,255,255,0.25);
      }}
      .glass {{
        background: {card_bg};
        border: {border};
        border-radius: 16px;
        margin-top:10px;
        padding: 16px;
        backdrop-filter: blur(10px);
        -webkit-backdrop-filter: blur(10px);
        box-shadow: {shadow};
        
      }}
      .metric {{ display: flex; flex-direction: column; gap: 9px; }}
      .metric .label {{ color: {subtext_color}; font-size: 0.9rem; }}
      .metric .value {{ font-size: 1.6rem; font-weight: 700; color: {text_color}; }}
      .chip {{
        display: inline-flex;
        gap: 8px;
        align-items: center;
        border-radius: 999px;
        padding: 6px 12px;
        background: rgba(255,255,255,0.12);
        border: 1px solid rgba(255,255,255,0.15);
        font-size: 0.9rem;

    

      }}
      [data-testid="stDataFrame"] div[role="grid"] {{ border-radius: 10px; overflow: hidden; }}
    </style>
    """, unsafe_allow_html=True)

# ========== HELPERS ==========
@st.cache_resource
def get_geocoder():
    return Nominatim(user_agent="ev_locator_ui")

@st.cache_resource
def load_dataset(excel_path: str):
    if not Path(excel_path).exists():
        st.error("Excel file not found. Put EV_Charging_Stations_With_Locality.xlsx in the app folder or update the path in the sidebar.")
        st.stop()
    df = pd.read_excel(excel_path)
    df = df.dropna(subset=['Latitude', 'Longitude', 'City', 'State'])
    for col in ["Station_Name", "Locality", "Charger_Type", "Availability"]:
        if col not in df.columns:
            df[col] = ""
    return df

@st.cache_resource
def load_models(artifacts_dir: str, excel_path: str, mode: str):
    ev = EVModels()
    art = Path(artifacts_dir)
    if mode == "train":
        metrics = train_and_save(excel_path, artifacts_dir)
        ev.load(artifacts_dir)
        return ev, metrics
    if mode == "load":
        ev.load(artifacts_dir)
        return ev, None
    try:
        ev.load(artifacts_dir)
        return ev, None
    except Exception:
        metrics = train_and_save(excel_path, artifacts_dir)
        ev.load(artifacts_dir)
        return ev, metrics

def suggest_best(query: str, choices: list, cutoff: int = 75):
    res = process.extractOne(query, choices)
    if res and res[1] >= cutoff:
        return res
    return None

def compute_distances(df: pd.DataFrame, origin: tuple) -> pd.DataFrame:
    ddf = df.copy()
    ddf["Distance_km"] = ddf.apply(lambda r: geodesic(origin, (r["Latitude"], r["Longitude"])).km, axis=1)
    return ddf.sort_values("Distance_km")

def render_results(df: pd.DataFrame, top_n: int = 5, show_distance: bool = True):
    view = df.copy()
    cols = ["Station_Name", "Locality", "City", "Charger_Type", "Availability"]
    if show_distance and "Distance_km" in view.columns:
        cols += ["Distance_km"]
        view["Distance_km"] = view["Distance_km"].map(lambda x: float(f"{x:.2f}"))
    view = view[cols]
    st.dataframe(view.head(top_n), use_container_width=True)

def render_map(df: pd.DataFrame, origin: tuple = None):
    """
    Simple Streamlit map without pydeck.
    Shows stations and optional user location.
    """
    map_df = df[["Latitude", "Longitude"]].copy()
    map_df.rename(columns={"Latitude": "lat", "Longitude": "lon"}, inplace=True)
    
    if origin:
        user_df = pd.DataFrame([{"lat": origin[0], "lon": origin[1]}])
        map_df = pd.concat([map_df, user_df], ignore_index=True)
    
    st.map(map_df)

# ========== SIDEBAR ==========
st.sidebar.header("⚙ Configuration")
theme = st.sidebar.radio("Theme", ["Light", "Dark"], horizontal=True, index=1)
accent = st.sidebar.color_picker("Accent Color", value="#7C3AED")
mode = st.sidebar.selectbox("Model mode", ["load_or_train", "load", "train"])
excel_path = st.sidebar.text_input("Dataset path", value="EV_Charging_Stations_With_Locality.xlsx")
artifacts_dir = st.sidebar.text_input("Artifacts folder", value="artifacts")
top_n = st.sidebar.slider("Top N results", 6, 50, 12, 2)

inject_css(primary=accent, dark=(theme == "Dark"))

# ========== DATA & MODELS ==========
df = load_dataset(excel_path)
with st.spinner("Loading models..."):
    ev, metrics = load_models(artifacts_dir=artifacts_dir, excel_path=excel_path, mode=mode)
if metrics:
    st.toast(f"Models trained. State acc={metrics['state_acc']:.3f}, City acc={metrics['city_acc']:.3f}")
geocoder = get_geocoder()

# ========== HERO ==========
st.markdown("""
<div class="hero">
  <div class="badge">⚡ EV Locator • AI Assisted</div>
  <h1>Find Charging Stations Faster</h1>
  <p>Smart search by place, fuzzy match, live distance, and coordinate-based predictions for city/state.</p>
</div>
""", unsafe_allow_html=True)

# ========== METRICS BAR ==========
total_stations = len(df)
total_cities = df["City"].nunique()
total_states = df["State"].nunique()
ctypes = df["Charger_Type"].fillna("").nunique()

colm1, colm2, colm3, colm4 = st.columns(4)
with colm1:
    st.markdown(f'<div class="glass metric"><div class="label">Stations</div><div class="value">🔌 {total_stations}</div></div>', unsafe_allow_html=True)
with colm2:
    st.markdown(f'<div class="glass metric"><div class="label">Cities</div><div class="value">🏙 {total_cities}</div></div>', unsafe_allow_html=True)
with colm3:
    st.markdown(f'<div class="glass metric"><div class="label">States</div><div class="value">🗺 {total_states}</div></div>', unsafe_allow_html=True)
with colm4:
    st.markdown(f'<div class="glass metric"><div class="label">Charger Types</div><div class="value">🔋 {ctypes}</div></div>', unsafe_allow_html=True)

st.markdown("")

# ========== TABS ==========
tab1, tab2 = st.tabs(["🔎 Find Stations", "📍 Predict from Coordinates"])

# ========== TAB 1 ==========
def perform_search():
    query_text = st.session_state["tab1_query"].strip()
    if not query_text:
        st.session_state["search_results"] = None
        return

    results = pd.DataFrame()
    states_lower = df["State"].dropna().str.lower().unique()
    cities_lower = df["City"].dropna().str.lower().unique()
    localities_lower = df["Locality"].dropna().str.lower().unique()
    q_lower = query_text.lower()

    if q_lower in localities_lower:
        results = df[df["Locality"].str.lower() == q_lower]
        scope = "locality"
    elif q_lower in cities_lower:
        results = df[df["City"].str.lower() == q_lower]
        scope = "city"
    elif q_lower in states_lower:
        results = df[df["State"].str.lower() == q_lower]
        scope = "state"
    else:
        fuzzy_loc = suggest_best(query_text, df["Locality"].dropna().astype(str).tolist())
        fuzzy_city = suggest_best(query_text, df["City"].dropna().astype(str).tolist())
        fuzzy_state = suggest_best(query_text, df["State"].dropna().astype(str).tolist())

        if fuzzy_loc:
            results = df[df["Locality"] == fuzzy_loc[0]]
            scope = "locality"
            st.info(f"Did you mean locality '{fuzzy_loc[0]}'?")
        elif fuzzy_city:
            results = df[df["City"] == fuzzy_city[0]]
            scope = "city"
            st.info(f"Did you mean city '{fuzzy_city[0]}'?")
        elif fuzzy_state:
            results = df[df["State"] == fuzzy_state[0]]
            scope = "state"
            st.info(f"Did you mean state '{fuzzy_state[0]}'?")

    if not results.empty:
        if st.session_state.get("tab1_use_coords", False):
            lat_input = st.session_state.get("tab1_lat", None)
            lon_input = st.session_state.get("tab1_lon", None)
            if lat_input is not None and lon_input is not None:
                origin = (lat_input, lon_input)
            else:
                origin = None
        else:
            loc_name = ""
            if scope == "locality":
                loc_name = f"{results['Locality'].iloc[0]}, {results['City'].iloc[0]}, India"
            elif scope == "city":
                loc_name = f"{results['City'].iloc[0]}, India"
            elif scope == "state":
                loc_name = f"{results['State'].iloc[0]}, India"
            loc = geocoder.geocode(loc_name)
            if loc:
                origin = (loc.latitude, loc.longitude)
            else:
                origin = (results["Latitude"].mean(), results["Longitude"].mean())

        results = compute_distances(results, origin)
        st.session_state["search_results"] = (results, query_text, scope, origin)
    else:
        st.session_state["search_results"] = None
        st.warning("No stations found matching your input.")

with tab1:
    query = st.text_input(
        "Enter State, City, or Locality",
        placeholder="e.g., Gujarat, Surat, Adajan",
        key="tab1_query",
        on_change=perform_search
    )
    use_coords = st.checkbox("Use exact coordinates for search", value=False, key="tab1_use_coords")

    if use_coords:
        lat_input = st.number_input("Latitude", value=23.0225, format="%.6f", key="tab1_lat")
        lon_input = st.number_input("Longitude", value=72.5714, format="%.6f", key="tab1_lon")

    if st.button("Search", key="tab1_search"):
        perform_search()

    if "search_results" in st.session_state and st.session_state["search_results"]:
        results, query_text, scope, origin = st.session_state["search_results"]
        st.markdown(f"### Nearest Stations to '{query_text}' (scope: {scope})")
        render_results(results, top_n=top_n, show_distance=True)
        st.markdown("### Map View")
        render_map(results.head(top_n), origin)


# ========== TAB 2 ==========
with tab2:
    st.markdown("### Predict City/State by Coordinates")
    
    c1, c2, c3 = st.columns([1,1,1])
    with c1: lat = st.number_input("Latitude", value=23.0225, format="%.6f", key="tab2_lat")
    with c2: lon = st.number_input("Longitude", value=72.5714, format="%.6f", key="tab2_lon")
    with c3: radius_km = st.slider("Nearby radius (km) for listing", 1, 50, 10, key="tab2_radius")

    cc1, cc2 = st.columns(2)
    with cc1: known_city = st.text_input("Known City (improves State prediction)", placeholder="e.g., Ahmedabad", key="tab2_known_city")
    with cc2: known_state = st.text_input("Known State (improves City prediction)", placeholder="e.g., Gujarat", key="tab2_known_state")

    if st.button("Predict", type="primary", key="tab2_predict"):
        chips = []
        if known_city.strip(): 
            chips.append(("Predicted State", ev.predict_state(lat, lon, known_city.strip()), "🗺"))
        if known_state.strip(): 
            chips.append(("Predicted City", ev.predict_city(lat, lon, known_state.strip()), "🏙"))
        
        if chips:
            st.markdown("#### Predictions")
            cc = st.columns(len(chips))
            for i, (label, value, icon) in enumerate(chips):
                with cc[i]:
                    st.markdown(
                        f'<div class="glass metric"><div class="label">{label}</div>'
                        f'<div class="value">{icon} {value}</div></div>', 
                        unsafe_allow_html=True
                    )
        else:
            st.info("Provide at least City or State for a prediction.")

        origin = (lat, lon)
        df2 = df.copy()
        df2["Distance_km"] = df2.apply(lambda r: geodesic(origin, (r["Latitude"], r["Longitude"])).km, axis=1)
        nearby = df2[df2["Distance_km"] <= float(radius_km)].sort_values("Distance_km")
        st.markdown("#### Nearby Stations (Top N)")

        if nearby.empty:
            st.warning("No stations within the selected radius.")
        else:
            render_results(nearby, top_n=top_n, show_distance=True)
            st.markdown("### Map View")
            render_map(nearby.head(top_n), origin)
