import streamlit as st
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Fix: Force non-interactive backend for Windows compatibility
import matplotlib.pyplot as plt
import seaborn as sns
import datetime
import io
import json
from datetime import datetime, timedelta
import random
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas
from difflib import get_close_matches
import time
import hashlib
import os
import re
import plotly.graph_objects as go
from google import genai
import threading
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
from google.genai.errors import ClientError  # Use ClientError for the new SDK
from google.genai import types

# Global lock to prevent threads from "racing" and hitting the limit together
api_lock = threading.Lock()

@retry(
    retry=retry_if_exception_type(ClientError),
    wait=wait_exponential(multiplier=2, min=10, max=65), # Wait 10s, 20s, 40s...
    stop=stop_after_attempt(5),
    reraise=True
)
def safe_gemini_call(prompt, system_instruction):
    """A thread-safe, throttled wrapper for the Gemini API."""
    # Fix: Throttle OUTSIDE the lock so other threads aren't blocked during sleep
    time.sleep(5)
    with api_lock:
        response = client.models.generate_content(
            model=MODEL_ID,
            contents=prompt,
            config={'system_instruction': system_instruction}
        )
        return response.text



# --- GEMINI AI CONFIGURATION ---


# --- STEP 2: Main Configuration ---
# --- NEW SAFE GEMINI CONFIGURATION ---
try:
    # Use the new Unified SDK client
    client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])
    # gemini-2.0-flash is recommended for 2026 free tier (10-15 RPM)
    MODEL_ID = "models/gemini-2.5-flash" 
except Exception as e:
    st.error(f"Configuration Error: {e}")

# Path for the local user database — absolute path avoids Windows working directory issues
USER_DB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "users.json")

def load_users():
    if os.path.exists(USER_DB):
        with open(USER_DB, "r") as f:
            return json.load(f)
    return {}

def save_user(name, email, phone, password, age, height, weight, gender): # Added gender
    users = load_users()
    if email in users:
        return False
    hashed_pw = hashlib.sha256(password.encode()).hexdigest()
    users[email] = {
        "name": name,
        "phone": phone,
        "password": hashed_pw,
        "age": age,
        "height": height,
        "weight": weight,
        "gender": gender # Added gender
    }
    with open(USER_DB, "w") as f:
        json.dump(users, f)
    return True

def authenticate(email, password):
    users = load_users()
    hashed_pw = hashlib.sha256(password.encode()).hexdigest()
    if email in users and users[email]["password"] == hashed_pw:
        return users[email]
    return None

def update_password(email, new_password):
    users = load_users()
    if email in users:
        hashed_pw = hashlib.sha256(new_password.encode()).hexdigest()
        users[email]["password"] = hashed_pw
        with open(USER_DB, "w") as f:
            json.dump(users, f)
        return True
    return False

def update_user_profile(email, name, age, height, weight, gender):
    """Update user profile fields in the database."""
    users = load_users()
    if email in users:
        users[email]["name"] = name
        users[email]["age"] = age
        users[email]["height"] = height
        users[email]["weight"] = weight
        users[email]["gender"] = gender
        with open(USER_DB, "w") as f:
            json.dump(users, f)
        return True
    return False

# ─── PROFILE (sub-account) helpers ────────────────────────────────────────────
PROFILE_COLORS = ["#e53935", "#1e88e5", "#f9a825", "#43a047", "#8e24aa", "#00897b"]
PROFILE_EMOJIS = ["😊", "🏃", "💪", "🧘", "🎯", "🌟"]  # kept for fallback

# Pre-made avatar illustrations using DiceBear adventurer style
# Each entry: (display_label, seed, bg_color)
AVATAR_OPTIONS = [
    ("Alex",    "Alex",    "#3b82f6"),
    ("Jordan",  "Jordan",  "#8b5cf6"),
    ("Sam",     "Sam",     "#10b981"),
    ("Riley",   "Riley",   "#f59e0b"),
    ("Morgan",  "Morgan",  "#ef4444"),
    ("Taylor",  "Taylor",  "#06b6d4"),
    ("Casey",   "Casey",   "#84cc16"),
    ("Quinn",   "Quinn",   "#f97316"),
    ("Avery",   "Avery",   "#ec4899"),
    ("Reese",   "Reese",   "#6366f1"),
    ("Skyler",  "Skyler",  "#14b8a6"),
    ("Drew",    "Drew",    "#a855f7"),
    ("Blake",   "Blake",   "#fb923c"),
    ("Parker",  "Parker",  "#22c55e"),
    ("Finley",  "Finley",  "#e879f9"),
    ("River",   "River",   "#38bdf8"),
    ("Sage",    "Sage",    "#fbbf24"),
    ("Phoenix", "Phoenix", "#f43f5e"),
    ("Rowan",   "Rowan",   "#2dd4bf"),
    ("Emery",   "Emery",   "#818cf8"),
]

def avatar_url(seed: str, bg: str = "#3b82f6", size: int = 120) -> str:
    """Return a DiceBear adventurer avatar URL."""
    bg_hex = bg.lstrip("#")
    return f"https://api.dicebear.com/7.x/adventurer/svg?seed={seed}&backgroundColor={bg_hex}&size={size}"

def get_profiles(email: str) -> list:
    """Return the list of profiles for this account email."""
    users = load_users()
    return users.get(email, {}).get("profiles", [])

def save_profiles(email: str, profiles: list):
    """Persist profiles list back to users.json."""
    users = load_users()
    if email in users:
        users[email]["profiles"] = profiles
        with open(USER_DB, "w") as f:
            json.dump(users, f)

def get_user_email(user_info: dict) -> str | None:
    """Find the email key for the currently logged-in user."""
    users = load_users()
    for email, u in users.items():
        if u.get("name") == user_info.get("name") and u.get("phone") == user_info.get("phone"):
            return email
    return None

def profile_session_key(profile_id: str, key: str) -> str:
    """Namespace a session state key by profile id."""
    return f"profile_{profile_id}_{key}"

def load_profile_session(profile: dict):
    """Load (or initialise) per-profile session state into the active slots."""
    pid = profile["id"]
    # health data
    hd_key = profile_session_key(pid, "health_data")
    if hd_key not in st.session_state:
        st.session_state[hd_key] = pd.DataFrame(columns=[
            'Date','Steps','Distance_km','Calories_Burned','Heart_Rate',
            'Weight_kg','Sleep_Hours','Water_Intake_Liters','Mood'
        ])
    st.session_state.health_data = st.session_state[hd_key]

    # chat
    ch_key = profile_session_key(pid, "all_chats")
    if ch_key not in st.session_state:
        st.session_state[ch_key] = {"Chat 1": []}
    st.session_state.all_chats = st.session_state[ch_key]

    # workout history
    wh_key = profile_session_key(pid, "workout_history")
    if wh_key not in st.session_state:
        st.session_state[wh_key] = []
    st.session_state.workout_history = st.session_state[wh_key]

    # calorie log
    cl_key = profile_session_key(pid, "calorie_log")
    if cl_key not in st.session_state:
        st.session_state[cl_key] = []
    st.session_state.calorie_log = st.session_state[cl_key]

def sync_profile_session(profile: dict):
    """Write the current active session data back to the profile namespace."""
    pid = profile["id"]
    st.session_state[profile_session_key(pid, "health_data")]    = st.session_state.get("health_data", pd.DataFrame())
    st.session_state[profile_session_key(pid, "all_chats")]      = st.session_state.get("all_chats", {"Chat 1": []})
    st.session_state[profile_session_key(pid, "workout_history")]= st.session_state.get("workout_history", [])
    st.session_state[profile_session_key(pid, "calorie_log")]    = st.session_state.get("calorie_log", [])

# Set page configuration
st.set_page_config(
    page_title="Health Dashboard",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Keep only this CSS in your main set_page_config area:
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #3366ff;
        text-align: center;
    }
    .sub-header {
        font-size: 1.8rem;
        color: #4d88ff;
    }
    .metric-card {
        background-color: #f0f5ff;
        border-radius: 10px;
        padding: 20px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    .good-health {
        color: #00cc66;
        font-weight: bold;
    }
    .moderate-health {
        color: #ffcc00;
        font-weight: bold;
    }
    .bad-health {
        color: #ff3333;
        font-weight: bold;
    }
    .stChat {
        border-radius: 10px;
        border: 1px solid #e6e6e6;
    }
        
    [data-theme="dark"] .recommendation-card {
        background-color: #333333 !important;
        color: white !important;
        border-left: 5px solid #9fd3c7 !important;
    }
    [data-theme="dark"] .recommendation-card * {
        color: inherit !important;
    }
            
    .recommendation-card {
    background-color: var(--secondary-background-color);
    color: var(--text-color);
    border-left: 5px solid var(--primary-color);
    padding: 15px;
    margin: 10px 0;
    border-radius: 10px;
}
    
    /* Dark mode styles */
    [data-theme="dark"] {
    --primary-color: #9fd3c7;
    --background-color: #1a1a1a;
    --secondary-background-color: #2d2d2d;
    --text-color: #ffffff;
}

[data-theme="dark"] .main {
    background-color: var(--background-color);
    color: var(--text-color);
}

[data-theme="dark"] .sidebar .sidebar-content {
    background-color: var(--secondary-background-color);
    color: var(--text-color);

    }
    
    [data-theme="dark"] .metric-card {
        background-color: var(--secondary-background-color);
        color: var(--text-color);
        border: 1px solid #444;
    }
    
    [data-theme="dark"] .recommendation-card {
        background-color: #333333;
        color: white;
        border-left: 5px solid #9fd3c7;
    }
    
    [data-theme="dark"] .stTextInput>div>div>input,
    [data-theme="dark"] .stSelectbox>div>div>select,
    [data-theme="dark"] .stTextArea>div>div>textarea {
        background-color: var(--secondary-background-color);
        color: var(--text-color);
    }
    
    [data-theme="dark"] .stDataFrame {
        background-color: var(--secondary-background-color);
        color: var(--text-color);
    }
    
    [data-theme="dark"] .st-bb {
        background-color: var(--secondary-background-color);
    }
    
    [data-theme="dark"] .stTable {
        background-color: var(--secondary-background-color);
        color: var(--text-color);
    }
    
    [data-theme="dark"] .st-bw {
        background-color: var(--secondary-background-color);
    }
    
    [data-theme="dark"] .st-ax {
        background-color: var(--secondary-background-color);
    }
    
    [data-theme="dark"] .st-ay {
        background-color: var(--secondary-background-color);
    }
    
    [data-theme="dark"] .st-az {
        background-color: var(--secondary-background-color);
    }
    
    [data-theme="dark"] .st-b0 {
        background-color: var(--secondary-background-color);
    }
    # --- ADD THIS INSIDE YOUR MAIN st.markdown CSS BLOCK ---
    .health-card {
    background: rgba(30, 32, 40, 0.92); /* Fix: Solid fallback replaces backdrop-filter blur (poor Windows GPU support) */
    border: 1px solid rgba(255, 255, 255, 0.1);
    border-radius: 24px;
    padding: 25px;
    margin-bottom: 20px;
    box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
    transition: all 0.4s cubic-bezier(0.175, 0.885, 0.32, 1.275);
    }

    .health-card:hover {
    transform: translateY(-8px);
    border-color: #3366ff;
    box-shadow: 0 12px 40px rgba(51, 102, 255, 0.2); /* Glowing hover effect */
    }
    .card-icon { font-size: 2rem; margin-bottom: 10px; }
    .card-label { color: #a0a0a0; font-size: 0.85rem; text-transform: uppercase; letter-spacing: 1px; }
    .card-value { font-size: 1.8rem; font-weight: bold; color: white; margin: 5px 0; }
    .card-goal { font-size: 0.75rem; color: #3366ff; font-weight: 600; }
    
    .achievement-card {
        background: linear-gradient(135deg, rgba(255, 215, 0, 0.1) 0%, rgba(255, 165, 0, 0.1) 100%);
        border: 1px solid rgba(255, 215, 0, 0.3);
        border-radius: 15px;
        padding: 15px;
        margin-top: 10px;
        display: flex;
        align-items: center;
        gap: 15px;
        animation: glow 2s infinite alternate;
    }
    @keyframes glow {
        from { box-shadow: 0 0 5px rgba(255, 215, 0, 0.2); }
        to { box-shadow: 0 0 15px rgba(255, 215, 0, 0.4); }
    }
    .badge-icon { font-size: 2.5rem; }
    .badge-text { color: #ffd700; font-weight: bold; font-size: 1.1rem; }
    
    /* Keep Navigation pinned to top when scrolling */
    header[data-testid="stHeader"] {
        position: fixed;
        top: 0;
        z-index: 999;
        background-color: rgba(14, 17, 23, 0.97); /* Fix: Removed backdrop-filter for Windows compatibility */
    }

    /* Add a hover effect to navigation pills */
    div[data-testid="stHorizontalBlock"] button:hover {
        border-color: #3366ff !important;
        background-color: rgba(51, 102, 255, 0.1) !important;
    }
    
    /* Health Assistant Bubble Styling */
    .stChatMessage {
        border-radius: 20px;
        margin-bottom: 10px;
        padding: 10px;
        border: 1px solid rgba(51, 102, 255, 0.2);
    
    }
    /* --- ADD THIS TO YOUR EXISTING CSS BLOCK --- */

    /* 1. Define the entrance animation */
    /* Disable all entrance animations for instant switching */
    .health-card, .recommendation-card, .achievement-card, .stChatMessage {
        animation: none !important;
    }
    [data-testid="stAppViewContainer"] {
        opacity: 1 !important;
    }
    /* Fast, instant section transitions */
    .main .block-container {
        animation: none !important;
    }

    /* --- NON-BLOCKING LOADING SPINNER --- */
    /* Streamlit's built-in st.spinner() handles loading state natively */
    /* Professional Grid Container */
    .metrics-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
        gap: 20px;
        margin-bottom: 30px;
    }

    /* Enhanced Health Card with better spacing */
    .health-card {
        background: rgba(30, 32, 40, 0.92); /* Fix: No backdrop-filter for cross-platform GPU compatibility */
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 20px;
        padding: 20px;
        text-align: center;
        transition: all 0.3s ease;
    }

    .health-card:hover {
        background: rgba(51, 102, 255, 0.05);
        border-color: #3366ff;
        transform: translateY(-5px);
    }
    /* Daily Goal Progress Styling */
    .progress-label {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 10px;
        font-weight: 600;
        color: white;
    }
    .progress-container {
        background: rgba(255, 255, 255, 0.05);
        border-radius: 20px;
        height: 12px;
        width: 100%;
        margin-bottom: 30px;
        overflow: hidden;
        border: 1px solid rgba(255, 255, 255, 0.1);
    }
    .progress-fill {
        height: 100%;
        background: linear-gradient(90deg, #3366ff, #00d2ff);
        box-shadow: 0 0 15px rgba(51, 102, 255, 0.5);
        transition: width 1.5s cubic-bezier(0.1, 0.8, 0.2, 1);
    }
    /* Chat input bar styling */
    .stChatInputContainer { padding-top: 0 !important; }
    
    .centered-greeting {
        text-align: center;
        margin-top: 5vh;
        margin-bottom: 20px;
    }

    .centered-greeting h1 {
        font-size: 3.5rem !important;
        background: linear-gradient(90deg, #4285f4, #9b72cb, #d96570);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }



    /* Hide standard UI elements */
    footer {display: none !important;}
    header {background-color: transparent !important;}

    /* Top navigation bar — pill-style buttons */
    div[data-testid="stHorizontalBlock"]:has(button[kind="primary"]) button,
    div[data-testid="stHorizontalBlock"]:has(button[kind="secondary"]) button {
        border-radius: 24px !important;
        font-size: 0.82rem !important;
        font-weight: 500 !important;
        padding: 6px 10px !important;
        transition: all 0.15s ease !important;
        white-space: nowrap !important;
    }

    /* Sidebar chat buttons */
    [data-testid="stSidebar"] .stButton button {
        text-align: left !important;
        white-space: nowrap !important;
        overflow: hidden !important;
        text-overflow: ellipsis !important;
        font-size: 0.78rem !important;
        border-radius: 10px !important;
    }
    /* Delete button — subtle */
    [data-testid="stSidebar"] div[data-testid="stHorizontalBlock"] > div:last-child .stButton button {
        background-color: transparent !important;
        border-color: transparent !important;
        color: #555 !important;
        font-size: 0.85rem !important;
    }
    [data-testid="stSidebar"] div[data-testid="stHorizontalBlock"] > div:last-child .stButton button:hover {
        color: #ff4444 !important;
        background-color: rgba(255,68,68,0.08) !important;
    }


            
    /* 5. Action Chips Styling */
    .stButton button {
        border-radius: 24px !important;
        background-color: #1e1e1e !important;
        border: 1px solid #3d3d3d !important;
        color: #a0a0a0 !important;
        transition: all 0.3s ease !important;
    }

    .stButton button:hover {
        border-color: #3366ff !important;
        color: #3366ff !important;
        background-color: rgba(51, 102, 255, 0.1) !important;
    }
</style>
""", unsafe_allow_html=True)


# Initialize session state variables if they don't exist
if 'health_data' not in st.session_state:
    st.session_state.health_data = pd.DataFrame(columns=[
        'Date', 'Steps', 'Distance_km', 'Calories_Burned', 'Heart_Rate', 
        'Weight_kg', 'Sleep_Hours', 'Water_Intake_Liters', 'Mood'
    ])

if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []

if 'dark_mode' not in st.session_state:
    st.session_state.dark_mode = False


# Function to greet user based on time
def greet_user():
    current_time = datetime.now()
    hour = current_time.hour
    
    if 5 <= hour < 12:
        greeting = "Good Morning"
    elif 12 <= hour < 17:
        greeting = "Good Afternoon"
    else:
        greeting = "Good Evening"
    
    return greeting

def check_achievements(recent_row):
    """Checks for health milestones and returns a list of earned badges"""
    badges = []
    
    if recent_row['steps'] >= 10000:
        badges.append(("🏆", "Step Master", "Reached 10,000 steps today!"))
    
    if recent_row['water_intake_liters'] >= 2.5:
        badges.append(("💧", "Hydration Hero", "Hit your daily water target."))
        
    if recent_row['sleep_hours'] >= 7.5:
        badges.append(("😴", "Rest King", "Got a perfect night's sleep."))
        
    if recent_row['heart_rate'] >= 60 and recent_row['heart_rate'] <= 80:
        badges.append(("❤️", "Steady Pulse", "Heart rate is in the optimal zone."))
        
    return badges

def styled_metric_card(icon, label, value, goal_text):
    """Helper to render a professional metric card"""
    st.markdown(f"""
    <div class="health-card">
        <div class="card-icon">{icon}</div>
        <div class="card-label">{label}</div>
        <div class="card-value">{value}</div>
        <div class="card-goal">{goal_text}</div>
    </div>
    """, unsafe_allow_html=True)

def generate_pro_chart(df, column, color="#3366ff", title="", plot_type="Line Chart"):
    # Sort and clean data to ensure a smooth timeline
    df_plot = df.sort_values(by='date').reset_index(drop=True)
    if df_plot.empty:
        return go.Figure()
        
    fig = go.Figure()

    # Goals for reference (kept static)
    goals = {
        'steps': 10000, 'distance_km': 8.0, 'calories_burned': 500,
        'heart_rate': 80, 'sleep_hours': 8, 'water_intake_liters': 2.5
    }

    # 1. CREATE PROGRESSIVE FRAMES 
    # Only create drawing frames if the data is time-series based to avoid overlapping
    frames = []
    if 'date' in df_plot.columns:
        for i in range(1, len(df_plot) + 1):
            if plot_type == "Line Chart":
                frame_data = [go.Scatter(x=df_plot['date'][:i], y=df_plot[column][:i])]
            elif plot_type == "Bar Chart":
                frame_data = [go.Bar(x=df_plot['date'][:i], y=df_plot[column][:i], marker_color=color)]
            else: # Histogram
                frame_data = [go.Histogram(x=df_plot[column][:i], marker_color=color)]
            
            frames.append(go.Frame(data=frame_data, name=str(i)))

    # 2. INITIAL DATA TRACE
    if plot_type == "Line Chart":
        fig.add_trace(go.Scatter(
            x=df_plot['date'], y=df_plot[column],
            mode='lines', 
            line=dict(color=color, width=4, shape='spline'),
            fill='tozeroy', 
            fillcolor=f'rgba{tuple(int(color.lstrip("#")[i:i+2], 16) for i in (0, 2, 4)) + (0.1,)}'
        ))
    elif plot_type == "Bar Chart":
        fig.add_trace(go.Bar(x=df_plot['date'], y=df_plot[column], marker_color=color, opacity=0.8))
    elif plot_type == "Histogram":
        fig.add_trace(go.Histogram(x=df_plot[column], marker_color=color, opacity=0.7))

    # Add static goal line
    if plot_type != "Histogram" and column in goals:
        fig.add_hline(
            y=goals[column], line_dash="dash", line_color="#ff4b2b", 
            annotation_text=f"Goal: {goals[column]}", annotation_position="top right"
        )

    # 3. APPLY AUTOMATIC ANIMATION CONFIG
    fig.frames = frames

    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color="white")),
        paper_bgcolor='rgba(0,0,0,0)', 
        plot_bgcolor='rgba(0,0,0,0)',
        font_color='#a0a0a0', 
        height=350, 
        margin=dict(l=10, r=10, t=50, b=10),
        xaxis=dict(showgrid=False, range=[df_plot['date'].min(), df_plot['date'].max()]),
        yaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)'),
        
        # Hidden configuration for immediate auto-start
        updatemenus=[dict(
            type="buttons",
            showactive=False,
            visible=False, 
            buttons=[dict(
                label="Play",
                method="animate",
                args=[None, {
                    "frame": {"duration": 30, "redraw": True},
                    "fromcurrent": True,
                    "transition": {"duration": 0},
                    "mode": "immediate"
                }]
            )]
        )]
    )

    # Force the browser to start the animation automatically
    fig.update_layout(
        updatemenus=[dict(
            buttons=[dict(
                args=[None, {"frame": {"duration": 30, "redraw": True}, "fromcurrent": True}],
                label="", method="animate"
            )],
            type="buttons", showactive=False, visible=False 
        )]
    )
    
    return fig

# Function to convert between metrics
def calculate_health_metrics(data_point):
    """Calculate related health metrics based on available data"""
    updated_data = data_point.copy()
    
    # If steps provided but not distance
    if pd.notna(data_point.get('steps')) and pd.isna(data_point.get('distance_km')):
        updated_data['distance_km'] = round(data_point['steps'] * 0.0008, 2)  # Approx conversion
    
    # If distance provided but not steps
    if pd.notna(data_point.get('distance_km')) and pd.isna(data_point.get('steps')):
        updated_data['steps'] = int(data_point['distance_km'] / 0.0008)
    
    # Calculate calories if we have distance or steps but no calories
    if pd.isna(data_point.get('calories_burned')) and (pd.notna(data_point.get('steps')) or pd.notna(data_point.get('distance_km'))):
        weight = data_point.get('weight_kg', 70)  # Default weight if not provided
        if pd.notna(data_point.get('steps')):
            updated_data['calories_burned'] = int(0.04 * data_point['steps'] * (weight/70))
        else:
            updated_data['calories_burned'] = int(60 * data_point['distance_km'] * (weight/70))
    
    # Estimate heart rate if not provided
    if pd.isna(data_point.get('heart_rate')) and pd.notna(data_point.get('distance_km')):
        # Basic estimate - would be more accurate with age, fitness level etc.
        base_rate = 70  # Resting heart rate
        intensity_factor = min(data_point['distance_km'] / 5, 2)  # Limit the factor
        updated_data['heart_rate'] = int(base_rate + (70 * intensity_factor))
    
    return updated_data

def generate_health_gauge(score):
    """Creates a professional radial gauge for the overall health score"""
    fig = go.Figure(go.Indicator(
        mode = "gauge+number",
        value = score,
        domain = {'x': [0, 1], 'y': [0, 1]},
        title = {'text': "Overall Health Score", 'font': {'size': 24, 'color': 'white'}},
        gauge = {
            'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "white"},
            'bar': {'color': "#3366ff"},
            'bgcolor': "rgba(0,0,0,0)",
            'borderwidth': 2,
            'bordercolor': "rgba(255,255,255,0.1)",
            'steps': [
                {'range': [0, 40], 'color': 'rgba(255, 75, 43, 0.3)'},
                {'range': [40, 70], 'color': 'rgba(255, 204, 0, 0.3)'},
                {'range': [70, 100], 'color': 'rgba(0, 204, 102, 0.3)'}
            ],
            'threshold': {
                'line': {'color': "white", 'width': 4},
                'thickness': 0.75,
                'value': score
            }
        }
    ))

    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        font={'color': "white", 'family': "Arial"},
        height=300,
        margin=dict(l=20, r=20, t=50, b=20)
    )
    return fig

# Function to analyze health status
def analyze_health_status(df):
    """Analyze health data and provide recommendations"""
    if df.empty:
        return "Not enough data to analyze health status", "not-available", "Please add health data to receive personalized recommendations.", ""
    
    # Calculate averages from last 7 days if available
    recent_data = df.sort_values(by='date', ascending=False).head(7)
    
    avg_steps = recent_data['steps'].mean()
    avg_sleep = recent_data['sleep_hours'].mean() if 'sleep_hours' in recent_data and not recent_data['sleep_hours'].isna().all() else 0
    avg_water = recent_data['water_intake_liters'].mean() if 'water_intake_liters' in recent_data and not recent_data['water_intake_liters'].isna().all() else 0
    avg_heart_rate = recent_data['heart_rate'].mean() 
    
    # Determine health status
    points = 0
    
    if avg_steps >= 10000:
        points += 2
    elif avg_steps >= 7000:
        points += 1
    
    if 6.5 <= avg_sleep <= 8.5:
        points += 2
    elif 5 <= avg_sleep < 6.5 or 8.5 < avg_sleep <= 10:
        points += 1
    
    if avg_water >= 2.5:
        points += 2
    elif avg_water >= 1.5:
        points += 1
    
    if 60 <= avg_heart_rate <= 80:
        points += 2
    elif 50 <= avg_heart_rate < 60 or 80 < avg_heart_rate <= 90:
        points += 1
    
    # Status based on points
    if points >= 6:
        status = "Good Health"
        status_class = "good-health"
    elif points >= 3:
        status = "Moderate Health"
        status_class = "moderate-health"
    else:
        status = "Needs Improvement"
        status_class = "bad-health"
    
    # Generate recommendations
    recommendations = []
    
    if avg_steps < 10000:
        recommendations.append("🚶‍♂️ **Activity:** Try to increase your daily steps to at least 10,000 for better cardiovascular health.")
    
    if avg_sleep < 6.5:
        recommendations.append("😴 **Sleep:** You may be sleep-deprived. Aim for 7-8 hours of quality sleep per night.")
    elif avg_sleep > 8.5:
        recommendations.append("😴 **Sleep:** Too much sleep can also be unhealthy. Try to maintain a consistent sleep schedule.")
    
    if avg_water < 2.5:
        recommendations.append("💧 **Hydration:** Increase your water intake to at least 2.5 liters per day for proper hydration.")
    
    if avg_heart_rate > 80:
        recommendations.append("❤️ **Heart Health:** Your average heart rate is elevated. Consider more relaxation techniques and consult a doctor if it persists.")
    
    if not recommendations:
        recommendations.append("🌟 **Maintenance:** You're doing great! Maintain your current healthy habits.")
    
    diet_plan = generate_diet_plan(status)
    
    return status, status_class, recommendations, diet_plan

# Function to generate diet plan based on health status
def generate_diet_plan(status):
    """Generate a personalized diet plan based on health status"""
    
    if status == "Good Health":
        return """
        **Balanced Diet Plan**
        
        *Breakfast:* Oatmeal with fruits and nuts or Greek yogurt with berries
        *Lunch:* Grilled chicken salad with olive oil dressing or Quinoa bowl with vegetables
        *Dinner:* Baked fish with roasted vegetables or Vegetable stir-fry with tofu
        *Snacks:* Fresh fruits, nuts, or vegetable sticks with hummus
        
        *Tip:* Maintain this balanced diet while ensuring adequate protein intake and plenty of vegetables.
        """
    
    elif status == "Moderate Health":
        return """
        **Improvement Diet Plan**
        
        *Breakfast:* Whole grain toast with avocado and eggs or Smoothie with spinach, banana, and protein
        *Lunch:* Lentil soup with a side salad or Turkey wrap with plenty of vegetables
        *Dinner:* Salmon with brown rice and steamed broccoli or Chicken and vegetable curry
        *Snacks:* Greek yogurt, apple with peanut butter, or a small handful of mixed nuts
        
        *Tip:* Focus on reducing processed foods and increasing fiber and protein intake.
        """
    
    else:  # Needs Improvement
        return """
        **Recovery Diet Plan**
        
        *Breakfast:* High-fiber cereal with milk and fruits or Vegetable omelet with whole grain toast
        *Lunch:* Large mixed vegetable salad with lean protein or Bean and vegetable soup
        *Dinner:* Grilled white fish with sweet potato and green vegetables or Tofu and vegetable stir-fry
        *Snacks:* Fresh fruits, vegetable sticks, or small portions of nuts
        
        *Tip:* Eliminate sugary drinks and processed foods. Increase water intake and focus on whole foods.
        """
    

def simulate_health_impact(steps, sleep, water, hr):
    """Simulates health status based on manual slider inputs"""
    # Create a dummy dataframe to reuse existing analysis logic
    dummy_df = pd.DataFrame([{
        'date': datetime.now(),
        'steps': steps,
        'sleep_hours': sleep,
        'water_intake_liters': water,
        'heart_rate': hr
    }])
    
    status, status_class, recs, _ = analyze_health_status(dummy_df)
    return status, status_class, recs

# Define which errors should trigger a retry
def is_retryable_error(exception):
    """Returns True if the error is a 429 (Rate Limit) or 5xx (Server Error)."""
    if isinstance(exception, ClientError):
        # 429 is Rate Limit, 500+ are transient server errors
        return exception.status_code in [429, 500, 502, 503, 504]
    return False

@retry(
    retry=retry_if_exception_type(ClientError), 
    wait=wait_exponential(multiplier=1, min=2, max=60), # Wait 2s, 4s, 8s... up to 60s
    stop=stop_after_attempt(5), # Stop trying after 5 failed attempts
    reraise=True # If it still fails after 5 tries, show the error
)

# --- CACHING & RETRY LOGIC ---
#1. ADD CACHING: Prevents calling the API again if the user asks the same thing
# 1. Update the Cached Wrapper
@st.cache_data(show_spinner=False, ttl=3600)
def get_gemini_response_with_files(prompt, health_summary_str, user_info_str, file_parts=None):
    # Fix: Use json.loads() instead of eval() — safer and faster on all platforms
    try:
        user_info = json.loads(user_info_str)
    except (json.JSONDecodeError, TypeError):
        user_info = eval(user_info_str)  # fallback only
    return get_gemini_with_retry(prompt, health_summary_str, user_info, file_parts)

# 2. Update the Core Logic
@retry(
    retry=retry_if_exception_type(ClientError),
    wait=wait_exponential(multiplier=2, min=10, max=60), 
    stop=stop_after_attempt(5),
    reraise=True
)
def get_gemini_with_retry(prompt, health_summary, user_info, file_parts=None):
    try:
        # Throttling to prevent 429 errors
        time.sleep(2) 
        
        system_instruction = f"""
        You are 'HealthHub AI' for {user_info['name']}. 
        Profile: Age {user_info['age']}, Weight {user_info['weight']}kg.
        Recent Data: {health_summary}
        
        Rules:
        - Carefully analyze any uploaded files (PDF lab reports or health photos).
        - Provide brief, actionable, data-driven advice.
        - ALWAYS include: 'Note: I am an AI, not a doctor.'
        """
        
        # 1. Initialize the list with the user's text prompt
        # Using the same variable name 'content_list' consistently
        content_list = [types.Part.from_text(text=prompt)]
        
        # 2. Safely add any files to the same list
        if file_parts:
            for f in file_parts:
                content_list.append(
                    types.Part.from_bytes(
                        data=f['data'],
                        mime_type=f['mime_type']
                    )
                )
        
        # 3. Call the model using 'content_list'
        response = client.models.generate_content(
            model=MODEL_ID,
            contents=content_list,  # This now matches perfectly
            config=types.GenerateContentConfig(
                system_instruction=system_instruction
            )
        )
        return response.text
    except Exception as e:
        return f"⚠️ API Error: {str(e)}"

# Function to save dataframe to various formats
def convert_df(df, file_format):
    """Convert DataFrame to the specified file format."""
    if file_format == 'csv':
        return df.to_csv(index=False).encode('utf-8')  # Ensure encoding for CSV
    elif file_format == 'json':
        return df.to_json(orient='records', indent=2).encode('utf-8')  # Pretty JSON
    elif file_format == 'excel':
        output = io.BytesIO()
        with pd.ExcelWriter(output, engine='xlsxwriter') as writer:
            df.to_excel(writer, sheet_name='Health_Data', index=False)
        return output.getvalue()  # Return binary data for Excel
    return None

# Function to generate different types of plots
def generate_plot(df, metric, title, plot_type='line', color='blue'):
    """Generate different types of plots for a given metric"""
    if df.empty or metric not in df.columns:
        st.warning(f"Cannot generate plot. The metric '{metric}' is missing or the data is empty.")
        return None

    # Ensure the 'date' column exists
    if 'date' not in df.columns:
        st.error("The 'date' column is missing from the data. Please ensure your data includes a 'date' column.")
        return None

    # Sort by date
    df['date'] = pd.to_datetime(df['date'], errors='coerce')
    df = df.dropna(subset=['date'])
    plot_df = df.sort_values(by='date')

    fig, ax = plt.subplots(figsize=(10, 5))

    if plot_type == 'line':
        ax.plot(plot_df['date'], plot_df[metric], marker='o', linestyle='-', color=color)
    elif plot_type == 'bar':
        ax.bar(plot_df['date'], plot_df[metric], color=color)
    elif plot_type == 'pie':
        value_counts = plot_df[metric].value_counts().head(5)
        ax.pie(value_counts, labels=value_counts.index, autopct='%1.1f%%', colors=sns.color_palette("pastel"))
    elif plot_type == 'hist':
        ax.hist(plot_df[metric], bins=10, color=color, edgecolor='black')

    ax.set_title(title, fontsize=14)
    if plot_type != 'pie':
        ax.set_xlabel('Date')
        ax.set_ylabel(metric.replace('_', ' ').title())
        ax.grid(True, alpha=0.3)

    plt.xticks(rotation=45)
    plt.tight_layout()
    return fig
def aggregate_weekly_data(df):
    """Aggregate data by week while preserving the date column for plotting"""
    if df.empty:
        return pd.DataFrame()
    
    # Ensure date is datetime
    df['date'] = pd.to_datetime(df['date'])
    
    # Create week column while keeping original date
    df['week_start'] = df['date'].dt.to_period('W').dt.start_time
    
    # Group by week and aggregate
    aggregated = df.groupby('week_start').agg({
        'steps': 'mean',
        'distance_km': 'mean',
        'calories_burned': 'mean',
        'heart_rate': 'mean',
        'weight_kg': 'mean',
        'sleep_hours': 'mean',
        'water_intake_liters': 'mean'
    }).reset_index()
    
    # Rename to 'date' for plotting compatibility
    aggregated = aggregated.rename(columns={'week_start': 'date'})
    
    return aggregated

def aggregate_monthly_data(df):
    """Aggregate data by month while preserving the date column for plotting"""
    if df.empty:
        return pd.DataFrame()
    
    # Ensure date is datetime
    df['date'] = pd.to_datetime(df['date'])
    
    # Create month column while keeping original date
    df['month_start'] = df['date'].dt.to_period('M').dt.start_time
    
    # Group by month and aggregate
    aggregated = df.groupby('month_start').agg({
        'steps': 'mean',
        'distance_km': 'mean',
        'calories_burned': 'mean',
        'heart_rate': 'mean',
        'weight_kg': 'mean',
        'sleep_hours': 'mean',
        'water_intake_liters': 'mean'
    }).reset_index()
    
    # Rename to 'date' for plotting compatibility
    aggregated = aggregated.rename(columns={'month_start': 'date'})
    
    return aggregated



# Function to display health status
def display_health_status():
    st.markdown("<h2 class='sub-header'>Health Status & Recommendations</h2>", unsafe_allow_html=True)
    
    if st.session_state.health_data.empty:
        st.info("No health data available. Please add data via the 'Upload Data' page.")
        return
    
    try:
        status, status_class, recommendations, diet_plan = analyze_health_status(st.session_state.health_data)

        # --- NEW: CALCULATE TOTAL SCORE FOR GAUGE ---
        recent_data = st.session_state.health_data.sort_values(by='date', ascending=False).head(7)
        
        # Simple weighted logic for a 0-100 score
        s_score = min((recent_data['steps'].mean() / 10000) * 25, 25)
        sl_score = min((recent_data['sleep_hours'].mean() / 8) * 25, 25)
        w_score = min((recent_data['water_intake_liters'].mean() / 2.5) * 25, 25)
        h_score = 25 if (60 <= recent_data['heart_rate'].mean() <= 80) else 15
        
        total_health_score = int(s_score + sl_score + w_score + h_score)
        
        # Display the Gauge at the top
        st.plotly_chart(generate_health_gauge(total_health_score), use_container_width=True)
        st.markdown("---")
        
        # ... (Rest of your existing display_health_status code)
        
        # Create two columns (Left: Advice, Right: Data Visuals)
        col1, col2 = st.columns([1, 1.2])
        
        with col1:
            st.markdown(f"### Status: <span class='{status_class}'>{status}</span>", unsafe_allow_html=True)
            
            st.markdown("#### 💡 Personalized Recommendations")
            for rec in recommendations:
                st.markdown(f"<div class='recommendation-card'>{rec}</div>", unsafe_allow_html=True)
            
            st.markdown("#### 🥗 Recommended Diet Plan")
            st.info(diet_plan) # Using st.info for a cleaner, contained look
        
        with col2:
            st.markdown("#### 📊 Health Metrics Score (%)")
            
            recent_data = st.session_state.health_data.sort_values(by='date', ascending=False).head(7)
            
            # 1. Calculation Logic
            metrics = {
                'Steps': recent_data['steps'].mean() / 10000 * 100 if not recent_data['steps'].isna().all() else 0,
                'Sleep': recent_data['sleep_hours'].mean() / 8 * 100 if 'sleep_hours' in recent_data and not recent_data['sleep_hours'].isna().all() else 0,
                'Water': recent_data['water_intake_liters'].mean() / 2.5 * 100 if 'water_intake_liters' in recent_data and not recent_data['water_intake_liters'].isna().all() else 0,
                'Heart Rate': 100 if (60 <= recent_data['heart_rate'].mean() <= 80) else 70 if (50 <= recent_data['heart_rate'].mean() < 60 or 80 < recent_data['heart_rate'].mean() <= 90) else 40
            }
            
            # 2. Professional Plotly Horizontal Bar Chart
            # --- FIXED HEALTH METRIC SCORE ANIMATION ---
            fig = go.Figure(go.Bar(
                x=list(metrics.values()),
                y=list(metrics.keys()),
                orientation='h',
                marker=dict(
                    color=['#3366ff', '#9b59b6', '#00d2ff', '#ff4b2b'],
                    line=dict(width=0)
                ),
                text=[f"{v:.0f}%" for v in metrics.values()],
                textposition='outside',
                cliponaxis=False
            ))

            fig.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font_color="white",
                height=350,
                margin=dict(l=0, r=50, t=20, b=0),
                xaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)', range=[0, 120]),
                yaxis=dict(showgrid=False),
                # This creates the automatic "flow" growth for the bars
                transition=dict(
                    duration=1000,
                    easing="cubic-in-out"
                )
            )
            st.plotly_chart(fig, use_container_width=True)
            
            # 3. Key Metrics (Professional Grid Layout)
            st.markdown("#### 📑 7-Day Averages")
            m_col1, m_col2 = st.columns(2)
            
            avg_steps = int(recent_data['steps'].mean()) if not recent_data['steps'].isna().all() else 0
            avg_sleep = round(recent_data['sleep_hours'].mean(), 1) if 'sleep_hours' in recent_data else 0
            avg_water = round(recent_data['water_intake_liters'].mean(), 1) if 'water_intake_liters' in recent_data else 0
            avg_hr = int(recent_data['heart_rate'].mean()) if not recent_data['heart_rate'].isna().all() else 0

            with m_col1:
                styled_metric_card("👣", "Steps", f"{avg_steps:,}", "Goal: 10k")
                styled_metric_card("💧", "Water", f"{avg_water}L", "Goal: 2.5L")
            with m_col2:
                styled_metric_card("😴", "Sleep", f"{avg_sleep}h", "Ideal: 8h")
                styled_metric_card("❤️", "Pulse", f"{avg_hr} BPM", "Norm: 60-80")

    except Exception as e:
        st.error(f"Error analyzing health status: {str(e)}")
# Function to display health report
def display_health_insights():
    st.markdown("<h2 class='sub-header'>Health Insights & Analytics</h2>", unsafe_allow_html=True)
    
    if st.session_state.health_data.empty:
        st.info("No health data available. Please add data via the 'Upload Data' page.")
        return

    df = st.session_state.health_data.copy()
    df['date'] = pd.to_datetime(df['date'])

    # --- SECTION 1: REPORT SUMMARY (Top Metrics) ---
    report_period = st.radio("Select Report Period:", ["Last 7 days", "Last 30 days", "All data"], horizontal=True)
    
    latest_date = df['date'].max()
    if report_period == "Last 7 days":
        filtered_df = df[df['date'] > (latest_date - pd.Timedelta(days=7))]
    elif report_period == "Last 30 days":
        filtered_df = df[df['date'] > (latest_date - pd.Timedelta(days=30))]
    else:
        filtered_df = df.copy()

    # Display Glassmorphism Summary Cards (Replaces standard metrics)
    st.markdown(f"### 📋 {report_period} Summary")
    sum_col1, sum_col2, sum_col3, sum_col4 = st.columns(4)
    with sum_col1:
        avg_steps = int(filtered_df['steps'].mean())
        styled_metric_card("👣", "Avg Steps", f"{avg_steps:,}", f"{int((avg_steps/10000)*100)}% of Goal")
    with sum_col2:
        avg_dist = round(filtered_df['distance_km'].mean(), 1)
        styled_metric_card("📍", "Avg Dist", f"{avg_dist} km", "Target: 8km")
    with sum_col3:
        avg_cal = int(filtered_df['calories_burned'].mean())
        styled_metric_card("🔥", "Avg Burn", f"{avg_cal}", "Daily Avg")
    with sum_col4:
        avg_hr = int(filtered_df['heart_rate'].mean())
        styled_metric_card("❤️", "Avg Pulse", f"{avg_hr} BPM", "Normal: 60-80")

    st.markdown("---")

    # --- SECTION 2: ANALYTICS (Interactive Tabs) ---
    st.markdown("### 📈 Data Analytics")
    tab1, tab2, tab3 = st.tabs(["Daily Trends", "Weekly Averages", "Monthly Overview"])

    # List of metrics to plot (EXCLUDING MOOD)
    available_metrics = [
        ('steps', 'Steps', '#3366ff'),
        ('distance_km', 'Distance', '#33cc33'),
        ('calories_burned', 'Calories', '#ff3366'),
        ('heart_rate', 'Heart Rate', '#ff6600'),
        ('sleep_hours', 'Sleep', '#9933ff'),
        ('water_intake_liters', 'Water', '#00ccff'),
        ('weight_kg', 'Weight', '#666666')
    ]

    with tab1:
        st.markdown("#### Daily Insights")
        plot_type = st.selectbox("Style:", ["Line Chart", "Bar Chart", "Histogram"], key="daily_pro")
        c1, c2 = st.columns(2)
        for i, (m, t, c) in enumerate(available_metrics):
            if m in df.columns:
                with c1 if i % 2 == 0 else c2:
                    st.plotly_chart(generate_pro_chart(df, m, c, f"Daily {t}", plot_type), use_container_width=True)

    with tab2:
        st.markdown("#### Weekly Insights")
        weekly_data = aggregate_weekly_data(df)
        if not weekly_data.empty:
            plot_type = st.selectbox("Style:", ["Line Chart", "Bar Chart", "Histogram"], key="weekly_pro")
            c1, c2 = st.columns(2)
            for i, (m, t, c) in enumerate(available_metrics):
                if m in weekly_data.columns:
                    with c1 if i % 2 == 0 else c2:
                        st.plotly_chart(generate_pro_chart(weekly_data, m, c, f"Weekly {t}", plot_type), use_container_width=True)

    with tab3:
        st.markdown("#### Monthly Insights")
        monthly_data = aggregate_monthly_data(df)
        if not monthly_data.empty:
            plot_type = st.selectbox("Style:", ["Line Chart", "Bar Chart", "Histogram"], key="monthly_pro")
            c1, c2 = st.columns(2)
            for i, (m, t, c) in enumerate(available_metrics):
                if m in monthly_data.columns:
                    with c1 if i % 2 == 0 else c2:
                        st.plotly_chart(generate_pro_chart(monthly_data, m, c, f"Monthly {t}", plot_type), use_container_width=True)

    # ... (Keep all existing Section 1 & 2 code)

    st.markdown("---")
    st.markdown("### 🔮 Health Goal Simulator (What-If?)")
    st.info("Adjust the sliders below to see how changes in your habits would affect your overall health status.")

    col_sim1, col_sim2 = st.columns([1, 1])

    with col_sim1:
        s_steps = st.slider("Daily Steps Goal", 0, 20000, 10000, step=500)
        s_sleep = st.slider("Sleep Goal (Hours)", 0.0, 12.0, 8.0, step=0.5)
        s_water = st.slider("Water Intake (Liters)", 0.0, 5.0, 2.5, step=0.1)
        s_hr = st.slider("Target Heart Rate (BPM)", 40, 120, 70)

    with col_sim2:
        # Run the simulation based on slider movement
        sim_status, sim_class, sim_recs = simulate_health_impact(s_steps, s_sleep, s_water, s_hr)
        
        st.markdown(f"#### Predicted Status: <span class='{sim_class}'>{sim_status}</span>", unsafe_allow_html=True)
        
        # Display the predicted health score gauge for the simulation
        # Calculate a quick score for the gauge
        sim_score = int(min((s_steps/10000)*25, 25) + min((s_sleep/8)*25, 25) + 
                        min((s_water/2.5)*25, 25) + (25 if 60 <= s_hr <= 80 else 15))
        
        st.plotly_chart(generate_health_gauge(sim_score), use_container_width=True)

    with st.expander("View Predicted Advice"):
        for r in sim_recs:
            st.write(r)

    # --- SECTION 3: EXPORT (The "Report" Part) ---
    st.markdown("---")
    with st.expander("📥 Export Full Health Report"):
        export_format = st.selectbox("Choose format:", ['csv', 'excel', 'json'])
        if st.download_button(f"Download {report_period} Report", data=convert_df(filtered_df, export_format), 
                              file_name=f"health_report_{report_period.replace(' ', '_')}.{export_format}"):
            st.success("Report downloaded!")


def process_uploaded_data(df):
    st.info("🔄 Summarizing your health trends with AI...")
    
    # 1. Create a compact summary for the AI
    # This gives the AI the "Big Picture" without hitting token limits
    stats_summary = df.describe().to_string()
    recent_activity = df.tail(7).to_string()
    
    # 2. Single prompt for the entire dataset
    prompt = f"""
    Analyze the following health dataset. 
    1. Identify the overall trend (improving/declining).
    2. Highlight any specific days with anomalies (e.g., high heart rate or low sleep).
    3. Provide 3 actionable goals for the coming week.
    
    Statistical Summary:
    {stats_summary}
    
    Recent Detailed Logs:
    {recent_activity}
    """
    
    # 3. One single API call (Uses your cached function)
    with st.spinner("Generating master report..."):
        active_profile = st.session_state.get("active_profile", st.session_state.user_info)
        response = get_gemini_response_with_files(
            prompt, 
            "Full Dataset Context", 
            json.dumps(active_profile)
        )
    
    st.success("✅ Master Analysis Complete!")
    # Return as a list to keep your existing UI logic compatible
    return [response]



# Function to handle file upload
def display_file_upload():
    st.markdown("<h2 class='sub-header'>Upload Health Data</h2>", unsafe_allow_html=True)
    uploaded_file = st.file_uploader("Choose a file", type=['csv', 'xlsx', 'json'])
    
    if uploaded_file is not None:
        try:
            if uploaded_file.name.endswith('.csv'):
                df = pd.read_csv(uploaded_file)
            elif uploaded_file.name.endswith('.xlsx'):
                df = pd.read_excel(uploaded_file)
            else:
                df = pd.read_json(uploaded_file)
            
            # --- FIX STARTS HERE: Case Insensitivity ---
            # 1. Force all column headers to lowercase and strip whitespace
            df.columns = [str(col).lower().strip() for col in df.columns]
            
            # 2. Handle specific common variations/misspellings
            # This maps 'Steps' or 'Step Count' to 'steps' automatically
            column_mapping = {
                'step': 'steps',
                'step count': 'steps',
                'distance': 'distance_km',
                'dist': 'distance_km',
                'calories': 'calories_burned',
                'cal': 'calories_burned',
                'heart rate': 'heart_rate',
                'bpm': 'heart_rate',
                'weight': 'weight_kg',
                'sleep': 'sleep_hours',
                'water': 'water_intake_liters'
            }
            
            # Rename columns based on partial matches if exact match isn't found
            for col in df.columns:
                for key, value in column_mapping.items():
                    if key in col and value not in df.columns:
                        df.rename(columns={col: value}, inplace=True)
            # --- FIX ENDS HERE ---

            # 3. CONVERT DATE (Critical for your specific CSV)
            # Your CSV uses DD-MM-YYYY, so dayfirst=True is essential
            df['date'] = pd.to_datetime(df['date'], dayfirst=True, errors='coerce')
            df = df.dropna(subset=['date'])
            
            # 4. Ensure all required columns exist (fill with 0 if missing)
            required_cols = ['steps', 'distance_km', 'calories_burned', 'heart_rate']
            for col in required_cols:
                if col not in df.columns:
                    df[col] = 0
            # --- ADD DATA PREVIEW HERE ---
            st.markdown("### 📋 Data Preview")
            st.write("Check if the columns and values look correct before loading:")
            
            # Display the first 5 rows with styling
            st.dataframe(df.head(), use_container_width=True)
            
            # Quick summary stats
            col_stat1, col_stat2, col_stat3 = st.columns(3)
            col_stat1.metric("Total Rows", len(df))
            col_stat2.metric("Date Range", f"{df['date'].min().strftime('%Y-%m-%d')} to {df['date'].max().strftime('%Y-%m-%d')}")
            col_stat3.metric("Detected Columns", len(df.columns))
            # ----------------------------

            # --- ADD THIS SECTION HERE ---
            st.markdown("---")
            st.subheader("Data Loading Preferences")
            col_choice1, col_choice2 = st.columns(2)
            with col_choice1:
                overwrite = st.checkbox("Replace existing data (Fresh Start)", value=True)
            with col_choice2:
                clear_chat = st.checkbox("Clear Assistant history", value=True)

            # --- UPDATED CONFIRMATION LOGIC WITH ANIMATION ---
            # --- Find this section in your display_file_upload function ---
            if st.button("Confirm and Load Data", use_container_width=True):
                # Professional 'Processing' Animation
                with st.spinner("🚀 Analyzing your health metrics and building your profile..."):
        
                    # 1. NEW: Trigger the AI Throttling/Analysis before final loading
                    # This will show the progress bar and respect the 429 rate limits
                    analysis_results = process_uploaded_data(df)
        
                    # 2. Existing Loading Logic
                    if overwrite or st.session_state.health_data.empty:
                        st.session_state.health_data = df.drop_duplicates(subset=['date']).copy()
                        msg = "Successfully loaded new dataset! Previous data cleared."
                    else:
                        combined = pd.concat([st.session_state.health_data, df], ignore_index=True)
                        st.session_state.health_data = combined.drop_duplicates(subset=['date']).sort_values('date')
                        msg = f"Added {len(df)} records to your existing history!"

                    if clear_chat:
                        st.session_state.chat_history = []

                # Success notification before redirecting
                st.success(f"Analysis Complete! {msg}")
                time.sleep(1.5) 
                st.rerun()
            # -------------------------------------------------
            
        except Exception as e:
            st.error(f"Error reading file: {str(e)}")
    
    
# Function to display health assistant
def display_health_assistant():
    current_chat_id = st.session_state.get('current_chat_id', 'Chat 1')
    chat_history = st.session_state.all_chats.get(current_chat_id, [])

    chip_prompt = None

    # 1. Centered Greeting + Action Chips — only when chat is empty
    if not chat_history:
        st.markdown(f"""
            <div class="centered-greeting" style="text-align: center; margin-top: 5vh;">
                <h1 style="font-size: 3.5rem; background: linear-gradient(90deg, #4285f4, #9b72cb, #d96570); -webkit-background-clip: text; -webkit-text-fill-color: transparent;">Hi {st.session_state.get('active_profile', st.session_state.user_info).get('name', st.session_state.user_info.get('name',''))}</h1>
                <h2 style="color: #888; font-weight: 400; font-size: 2.2rem;">Where should we start?</h2>
            </div>
        """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        cols = st.columns([1, 1, 1, 1])
        chip_options = {
            "🍎 Diet Plan": "Based on my recent data, please generate a personalized diet plan.",
            "💪 Workout": "Can you suggest a workout routine tailored to my activity levels?",
            "📊 My Trends": "Analyze my health metrics and identify any recent trends.",
            "📝 Daily Log": "I want to log my health metrics for today."
        }
        for i, (label, p_text) in enumerate(chip_options.items()):
            with cols[i]:
                if st.button(label, use_container_width=True):
                    chip_prompt = p_text

    # 2. Chat Message Display Area — always below greeting/chips
    chat_container = st.container()
    with chat_container:
        for message in chat_history:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

    # 3. Input
    prompt = st.chat_input("Ask HealthHub AI...")
    
    # Logic Processing
    final_input = prompt or chip_prompt

    if final_input:
        st.session_state.all_chats[current_chat_id].append({"role": "user", "content": final_input})
        with chat_container:
            with st.chat_message("user"):
                st.markdown(final_input)
        
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                file_parts = []
                active_files = st.session_state.get("assistant_file_uploader")
                if active_files:
                    for f in active_files:
                        file_parts.append({"mime_type": f.type, "data": f.getvalue()})

                response = get_gemini_response_with_files(
                    final_input, 
                    st.session_state.health_data.tail(7).to_string(), 
                    json.dumps(st.session_state.get("active_profile", st.session_state.user_info)),
                    file_parts
                )
                st.markdown(response)
        
        st.session_state.all_chats[current_chat_id].append({"role": "assistant", "content": response})
        st.rerun()

def animated_metric(icon, label, final_value, goal_text, unit=""):
    """Creates a smooth count-up animation without repeating elements"""
    placeholder = st.empty()
    steps = 10  # Reduced steps for snappier feel
    
    # Extract numeric value for animation
    try:
        if isinstance(final_value, (int, float)):
            target_num = float(final_value)
        else:
            target_num = float(re.sub(r'[^\d.]', '', str(final_value)))
    except (ValueError, TypeError):
        target_num = 0
    
    for i in range(steps + 1):
        # Calculate the incrementing value
        current = (target_num / steps) * i
        
        # Format the number based on metric type
        if label in ["Steps", "Calories"]:
            display_val = f"{int(current):,}"
        else:
            display_val = f"{current:.1f}"
            
        # Use placeholder.markdown to OVERWRITE the same spot in the grid
        placeholder.markdown(f"""
        <div class="health-card">
            <div class="card-icon">{icon}</div>
            <div class="card-label">{label}</div>
            <div class="card-value">{display_val} {unit}</div>
            <div class="card-goal">{goal_text}</div>
        </div>
        """, unsafe_allow_html=True)
        
        # Small delay for the animation effect
        time.sleep(0.01)

# Function to display dashboard
def display_dashboard():
    st.markdown("<h2 class='sub-header'>Dashboard Overview</h2>", unsafe_allow_html=True)
    
    if st.session_state.health_data.empty:
        st.info("No health data available. Please add data via the 'Upload Data' page.")
        return
    
    # 1. Data Preparation
    # Ensure date column is datetime and get the most recent record
    st.session_state.health_data['date'] = pd.to_datetime(st.session_state.health_data['date'])
    recent = st.session_state.health_data.sort_values(by='date', ascending=False).iloc[0]
    # --- NEW: DAILY GOAL PROGRESS CALCULATION ---
    # Calculate % for each core metric based on your defined goals
    step_p = min(recent['steps'] / 10000, 1.0)
    sleep_p = min(recent['sleep_hours'] / 8, 1.0)
    water_p = min(recent['water_intake_liters'] / 2.5, 1.0)
    cal_p = min(recent['calories_burned'] / 500, 1.0)
    
    # Combined average score
    total_progress = int(((step_p + sleep_p + water_p + cal_p) / 4) * 100)

    # Display Progress Bar
    st.markdown(f"""
    <div style="margin-top: 20px;">
        <div class="progress-label">
            <span>🚀 Overall Daily Goal Completion</span>
            <span>{total_progress}%</span>
        </div>
        <div class="progress-container">
            <div class="progress-fill" style="width: {total_progress}%;"></div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    # --- PRO-TIP: ADD A MOTIVATIONAL QUOTE BASED ON PROGRESS ---
    if total_progress >= 100:
        st.success("🌟 Incredible! You've crushed all your daily targets!")
    elif total_progress >= 75:
        st.info("💪 You're almost there! Keep that momentum going.")
    elif total_progress >= 50:
        st.warning("⚡ Halfway point reached. Let's finish the day strong!")
    # ... rest of your grid code ...
    # 2. THE NEW GRID LAYOUT (With Animated Metrics)
    st.markdown("### 📊 Live Health Metrics")
    
    # Organized Grid Layout
    st.markdown('<div class="metrics-grid">', unsafe_allow_html=True)
    
    # FIX: Use 2 rows of 4 columns explicitly without the manual HTML grid wrapper
    # Row 1
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        animated_metric("👣", "Steps", recent['steps'], "Goal: 10k")
    with col2:
        animated_metric("📍", "Distance", recent['distance_km'], "Goal: 8km", "km")
    with col3:
        animated_metric("🔥", "Calories", recent['calories_burned'], "Daily Burn")
    with col4:
        animated_metric("⚖️", "Weight", recent['weight_kg'], "Stable", "kg")
    
    # Row 2
    col5, col6, col7, col8 = st.columns(4)
    with col5:
        animated_metric("❤️", "Pulse", recent['heart_rate'], "60-80 BPM", "BPM")
    with col6:
        animated_metric("😴", "Sleep", recent['sleep_hours'], "Ideal: 8h", "h")
    with col7:
        animated_metric("💧", "Water", recent['water_intake_liters'], "Goal: 2.5L", "L")
    with col8:
        _p = st.session_state.get("active_profile", st.session_state.user_info)
        try:
            bmi_val = round(float(_p['weight']) / ((float(_p['height'])/100)**2), 1)
        except Exception:
            bmi_val = 0
        animated_metric("🧬", "BMI Score", bmi_val, "Healthy: 18-25")
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Achievements & Trends remain below
    
    # Inside display_dashboard() after metrics grid
    badges = check_achievements(recent)
    
    if badges:
        st.markdown("### 🏅 Today's Achievements")
        cols = st.columns(len(badges))
        for i, (icon, title, desc) in enumerate(badges):
            with cols[i]:
                st.markdown(f"""
                <div class="achievement-card">
                    <div class="badge-icon">{icon}</div>
                    <div>
                        <div class="badge-text">{title}</div>
                        <div style="font-size: 0.8rem; color: #a0a0a0;">{desc}</div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

    # 3. Chart Section (Below the cards)
    st.markdown("---")
    st.markdown("### 📈 Recent Activity Trends")
    
    # Check if we have data to plot
    if not st.session_state.health_data.empty:
        # --- THE NEW IMPLEMENTATION ---
        # One clean call to our new pro helper
        fig = generate_pro_chart(st.session_state.health_data, 'steps', '#3366ff', "7-Day Step Count")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Not enough data to display recent activity trends.")
    
    

    # Initialize session state for dark mode if it doesn't exist
    if 'dark_mode' not in st.session_state:
        st.session_state.dark_mode = False 

 

#simplified toggle function

def toggle_dark_mode():
    """Toggle dark mode state without directly calling rerun"""
    st.session_state.dark_mode = not st.session_state.dark_mode
   
    

    # Set the theme in Streamlit's config
    if st.session_state.dark_mode:
        st._config.set_option("theme.base", "dark")
    else:
        st._config.set_option("theme.base", "light")
    
def display_profile_picker():
    """Netflix-style 'Who's using HealthHub?' screen shown after login, before dashboard."""
    email = get_user_email(st.session_state.user_info)
    if not email:
        st.session_state.profile_selected = True
        return

    profiles = get_profiles(email)

    # ── FULL-PAGE STYLES ──────────────────────────────────────────
    st.markdown("""
    <style>
        [data-testid="stSidebar"]{display:none!important}
        footer,header{display:none!important}
        #MainMenu{visibility:hidden}
        .block-container{padding-top:0!important;max-width:100%!important}
        .stApp{background:#050912!important}

        .profile-avatar {
            width: 120px; height: 120px; border-radius: 16px;
            display: flex; align-items: center; justify-content: center;
            font-size: 3rem; cursor: pointer;
            transition: all 0.2s ease; border: 3px solid transparent;
            margin: 0 auto;
        }
        .profile-avatar:hover { transform: scale(1.08); border-color: white; }

        .stButton>button {
            background: transparent !important;
            border: 2px solid rgba(255,255,255,0.15) !important;
            color: #a0a0a0 !important;
            border-radius: 8px !important;
        }
        .stButton>button:hover {
            border-color: white !important;
            color: white !important;
        }
    </style>
    """, unsafe_allow_html=True)

    # ── HEADER ────────────────────────────────────────────────────
    st.markdown("""
    <div style="text-align:center; padding: 60px 0 40px;">
        <div style="font-size:2.2rem; font-weight:800; color:white; letter-spacing:1px;">
            Who's using <span style="color:#3d8eff;">HealthHub</span>?
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── MANAGE / ADD toggle ────────────────────────────────────────
    manage_mode = st.session_state.get("profile_manage_mode", False)

    # ── PROFILE GRID ──────────────────────────────────────────────
    max_profiles = 5
    display_items = profiles + ([None] if len(profiles) < max_profiles else [])  # +1 "Add" slot

    cols = st.columns(len(display_items), gap="large")

    for i, item in enumerate(display_items):
        with cols[i]:
            if item is None:
                # Add Profile button
                st.markdown("""
                <div style="text-align:center; padding:10px 0;">
                    <div style="width:120px; height:120px; border-radius:50%;
                                background:rgba(255,255,255,0.08); border:3px dashed rgba(255,255,255,0.25);
                                display:flex; align-items:center; justify-content:center;
                                font-size:2.8rem; margin:0 auto; cursor:pointer;">➕</div>
                    <div style="color:#888; font-size:0.9rem; margin-top:12px;">Add Profile</div>
                </div>
                """, unsafe_allow_html=True)
                if st.button("Add", key="add_profile_btn", use_container_width=True):
                    st.session_state.show_add_profile = True
                    st.rerun()
            else:
                # Existing profile — illustrated avatar
                seed = item.get("avatar_seed", AVATAR_OPTIONS[0][1])
                bg   = item.get("avatar_bg",   AVATAR_OPTIONS[0][2])
                name = item.get("name", "Profile")
                img  = avatar_url(seed, bg, 120)

                if manage_mode:
                    st.markdown(f"""
                    <div style="text-align:center; padding:10px 0;">
                        <div style="position:relative; width:120px; margin:0 auto;">
                            <img src="{img}"
                                 style="width:120px;height:120px;border-radius:50%;
                                        border:3px solid rgba(255,255,255,0.3);
                                        background:{bg};padding:4px;opacity:0.75;">
                            <div style="position:absolute; bottom:-4px; right:-4px; width:30px; height:30px;
                                        background:#1a1a2e; border-radius:50%; border:2px solid #555;
                                        display:flex; align-items:center; justify-content:center;
                                        font-size:0.85rem;">✏️</div>
                        </div>
                        <div style="color:white; font-size:0.95rem; font-weight:600; margin-top:14px;">{name}</div>
                    </div>
                    """, unsafe_allow_html=True)
                    col_e, col_d = st.columns(2)
                    with col_e:
                        if st.button("Edit", key=f"edit_p_{i}", use_container_width=True):
                            st.session_state.editing_profile_idx = i
                            st.session_state.show_edit_profile   = True
                            st.session_state.avatar_picker_idx   = next(
                                (j for j, a in enumerate(AVATAR_OPTIONS) if a[1] == seed), 0)
                            st.rerun()
                    with col_d:
                        if len(profiles) > 1:
                            if st.button("Del", key=f"del_p_{i}", use_container_width=True):
                                profiles.pop(i)
                                save_profiles(email, profiles)
                                st.rerun()
                else:
                    st.markdown(f"""
                    <div style="text-align:center; padding:10px 0;">
                        <img src="{img}"
                             style="width:120px;height:120px;border-radius:50%;
                                    border:3px solid transparent;background:{bg};padding:4px;
                                    margin:0 auto;display:block;
                                    transition:all 0.2s ease;cursor:pointer;">
                        <div style="color:white; font-size:1rem; font-weight:600; margin-top:12px;">{name}</div>
                        <div style="color:#5a7099; font-size:0.78rem; margin-top:2px;">
                            {item.get("age","—")} yrs · {item.get("gender","—")}
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                    if st.button("▶ Select", key=f"sel_p_{i}", use_container_width=True, type="primary"):
                        st.session_state.active_profile      = item
                        st.session_state.profile_selected    = True
                        load_profile_session(item)
                        st.session_state.active_tab          = "Dashboard"
                        st.session_state.current_chat_id     = "Chat 1"
                        st.session_state.profile_manage_mode = False
                        st.rerun()

    st.markdown("<div style='height:32px'></div>", unsafe_allow_html=True)

    # ── MANAGE / DONE button ──────────────────────────────────────
    _, btn_c, _ = st.columns([2, 1, 2])
    with btn_c:
        if manage_mode:
            if st.button("✅ Done", use_container_width=True):
                st.session_state.profile_manage_mode = False
                st.rerun()
        else:
            if st.button("✏️ Manage Profiles", use_container_width=True):
                st.session_state.profile_manage_mode = True
                st.rerun()

    # ── ADD PROFILE MODAL ─────────────────────────────────────────
    if st.session_state.get("show_add_profile", False):
        _profile_form_dialog(email, profiles, mode="add")

    # ── EDIT PROFILE MODAL ────────────────────────────────────────
    if st.session_state.get("show_edit_profile", False):
        idx = st.session_state.get("editing_profile_idx", 0)
        _profile_form_dialog(email, profiles, mode="edit", edit_idx=idx)

    # ── LOGOUT ───────────────────────────────────────────────────
    st.markdown("<div style='height:20px'></div>", unsafe_allow_html=True)
    _, lo_c, _ = st.columns([3, 1, 3])
    with lo_c:
        if st.button("🚪 Sign Out", use_container_width=True):
            for key in list(st.session_state.keys()):
                del st.session_state[key]
            st.rerun()


def _profile_form_dialog(email, profiles, mode="add", edit_idx=0):
    """Inline form for adding or editing a profile — with illustrated avatar picker."""
    import uuid
    is_edit  = (mode == "edit")
    existing = profiles[edit_idx] if is_edit and edit_idx < len(profiles) else {}

    st.markdown("---")
    st.markdown(f"### {'✏️ Edit' if is_edit else '➕ Add'} Profile")

    # ── AVATAR PICKER (visual grid, outside form so clicks work) ──
    avatar_labels = [a[0] for a in AVATAR_OPTIONS]
    cur_seed = existing.get("avatar_seed", AVATAR_OPTIONS[0][1])
    cur_bg   = existing.get("avatar_bg",   AVATAR_OPTIONS[0][2])
    # Find current selection index
    cur_idx  = next((i for i, a in enumerate(AVATAR_OPTIONS) if a[1] == cur_seed), 0)
    if "avatar_picker_idx" not in st.session_state:
        st.session_state.avatar_picker_idx = cur_idx

    st.markdown("**Choose Avatar**")
    # Show currently selected avatar large
    sel = AVATAR_OPTIONS[st.session_state.avatar_picker_idx]
    st.markdown(f"""
    <div style="display:flex;align-items:center;gap:16px;margin-bottom:12px;">
        <img src="{avatar_url(sel[1], sel[2], 90)}"
             style="width:90px;height:90px;border-radius:50%;
                    border:3px solid {sel[2]};background:{sel[2]};padding:4px;">
        <div>
            <div style="color:white;font-weight:700;font-size:1rem;">{sel[0]}</div>
            <div style="color:#5a7099;font-size:0.78rem;">Selected avatar style</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Grid of avatar options — 5 per row
    rows = [AVATAR_OPTIONS[i:i+5] for i in range(0, len(AVATAR_OPTIONS), 5)]
    for row in rows:
        cols = st.columns(len(row))
        for ci, (label, seed, bg) in enumerate(row):
            global_idx = AVATAR_OPTIONS.index((label, seed, bg))
            is_sel = (global_idx == st.session_state.avatar_picker_idx)
            with cols[ci]:
                st.markdown(f"""
                <div style="text-align:center;">
                    <img src="{avatar_url(seed, bg, 60)}"
                         style="width:56px;height:56px;border-radius:50%;
                                border:3px solid {'white' if is_sel else bg};
                                background:{bg};padding:2px;
                                cursor:pointer;
                                box-shadow:{'0 0 12px '+bg if is_sel else 'none'};">
                    <div style="font-size:0.65rem;color:{'white' if is_sel else '#666'};
                                margin-top:4px;">{label}</div>
                </div>
                """, unsafe_allow_html=True)
                if st.button("✓" if is_sel else "○", key=f"av_{global_idx}_{mode}",
                             use_container_width=True,
                             type="primary" if is_sel else "secondary"):
                    st.session_state.avatar_picker_idx = global_idx
                    st.rerun()

    st.markdown("---")

    # ── PROFILE DETAILS FORM ──────────────────────────────────────
    with st.form(f"profile_form_{mode}"):
        col_left, col_right = st.columns([1, 1])
        with col_left:
            p_name   = st.text_input("Profile Name", value=existing.get("name", ""),
                                     placeholder="e.g. Dad, Mom, Kid")
            p_gender = st.selectbox("Gender", ["Male", "Female", "Other", "Prefer not to say"],
                index=["Male","Female","Other","Prefer not to say"].index(existing.get("gender","Male"))
                      if existing.get("gender","Male") in ["Male","Female","Other","Prefer not to say"] else 0)
            p_age    = st.number_input("Age", 5, 100, int(existing.get("age", 25)))
        with col_right:
            p_height = st.number_input("Height (cm)", 80, 250, int(existing.get("height", 170)))
            p_weight = st.number_input("Weight (kg)", 20, 250, int(existing.get("weight", 70)))

        save_btn   = st.form_submit_button("💾 Save Profile", use_container_width=True)
        cancel_btn = st.form_submit_button("Cancel",          use_container_width=True)

    if save_btn and p_name.strip():
        chosen    = AVATAR_OPTIONS[st.session_state.avatar_picker_idx]
        profile_obj = {
            "id":          existing.get("id", str(uuid.uuid4())[:8]),
            "name":        p_name.strip(),
            "gender":      p_gender,
            "age":         p_age,
            "height":      p_height,
            "weight":      p_weight,
            "avatar_seed": chosen[1],
            "avatar_bg":   chosen[2],
        }
        if is_edit:
            profiles[edit_idx] = profile_obj
        else:
            profiles.append(profile_obj)
        save_profiles(email, profiles)
        del st.session_state["avatar_picker_idx"]
        st.session_state.show_add_profile  = False
        st.session_state.show_edit_profile = False
        st.rerun()

    if cancel_btn:
        if "avatar_picker_idx" in st.session_state:
            del st.session_state["avatar_picker_idx"]
        st.session_state.show_add_profile  = False
        st.session_state.show_edit_profile = False
        st.rerun()


def _ensure_default_profile(email, user_info):
    """If the account has no profiles yet, create one from the account info."""
    import uuid
    profiles = get_profiles(email)
    if not profiles:
        seed, bg = AVATAR_OPTIONS[0][1], AVATAR_OPTIONS[0][2]
        profiles = [{
            "id":          str(uuid.uuid4())[:8],
            "name":        user_info.get("name", "Me"),
            "gender":      user_info.get("gender", "Other"),
            "age":         user_info.get("age", 25),
            "height":      user_info.get("height", 170),
            "weight":      user_info.get("weight", 70),
            "avatar_seed": seed,
            "avatar_bg":   bg,
        }]
        save_profiles(email, profiles)
    return profiles


def display_auth_page():
    # Initialize session states for page flow
    if 'started' not in st.session_state:
        st.session_state.started = False
    if 'reset_mode' not in st.session_state:
        st.session_state.reset_mode = False

    # --- CSS ANIMATIONS ---
    st.markdown("""
    <style>
        .stApp { animation: fadeIn 1.2s ease-in; }
        @keyframes fadeIn { 0% { opacity: 0; } 100% { opacity: 1; } }
        
        .main-header { font-size: 2.5rem; color: #3366ff; text-align: center; margin-bottom: 20px; }
        .landing-container { text-align: center; padding: 100px 20px; }
    </style>
    """, unsafe_allow_html=True)

    # --- 1. LANDING PAGE ---
    # --- 1. ENHANCED LANDING PAGE ---
    if not st.session_state.started:

        # ── GLOBAL STYLES ─────────────────────────────────────────
        st.markdown("""
        <style>
        [data-testid="stSidebar"]{display:none!important}
        footer,header{display:none!important}
        #MainMenu{visibility:hidden}
        .block-container{padding:0!important;max-width:100%!important}
        .stApp{background:#050912!important}

        /* CTA button */
        .stButton>button{
            background:linear-gradient(135deg,#3d8eff,#1b5de0)!important;
            color:#fff!important;border:none!important;
            border-radius:50px!important;height:54px!important;
            font-size:1rem!important;font-weight:700!important;
            letter-spacing:.5px!important;
            box-shadow:0 4px 24px rgba(61,142,255,.4)!important;
            transition:all .2s ease!important}
        .stButton>button:hover{
            transform:translateY(-3px)!important;
            box-shadow:0 8px 32px rgba(61,142,255,.55)!important}

        /* Card glow on hover */
        .feat-card{
            background:linear-gradient(145deg,#0c1222,#080e1c);
            border:1px solid #0f1a30;border-radius:20px;
            padding:30px 26px;height:100%;
            position:relative;overflow:hidden;
            transition:all .3s ease;cursor:default;}
        .feat-card:hover{
            border-color:rgba(61,142,255,.5)!important;
            box-shadow:0 0 28px rgba(61,142,255,.18),0 8px 32px rgba(61,142,255,.12)!important;
            transform:translateY(-4px)!important;}

        .feat-card-hl{
            background:linear-gradient(145deg,#0d1b40,#091235);
            border:1px solid rgba(61,142,255,.28);border-radius:20px;
            padding:30px 26px;height:100%;
            position:relative;overflow:hidden;
            box-shadow:0 8px 36px rgba(61,142,255,.12);
            transition:all .3s ease;cursor:default;}
        .feat-card-hl:hover{
            border-color:rgba(61,142,255,.7)!important;
            box-shadow:0 0 40px rgba(61,142,255,.28),0 12px 40px rgba(61,142,255,.18)!important;
            transform:translateY(-4px)!important;}

        .mini-card{
            background:linear-gradient(145deg,#0c1222,#080e1c);
            border:1px solid #0f1a30;border-radius:18px;padding:22px;
            display:flex;align-items:center;gap:16px;
            transition:all .3s ease;cursor:default;}
        .mini-card:hover{
            border-color:rgba(61,142,255,.4)!important;
            box-shadow:0 0 22px rgba(61,142,255,.14)!important;
            transform:translateY(-3px)!important;}
        </style>
        """, unsafe_allow_html=True)

        # ── NAVBAR ────────────────────────────────────────────────
        st.markdown(
            '<div style="position:fixed;top:0;left:0;right:0;z-index:1000;'
            'display:flex;align-items:center;justify-content:space-between;'
            'padding:18px 5%;background:rgba(5,9,18,.95);'
            'border-bottom:1px solid rgba(61,142,255,.12);">'
            '<div style="font-size:1.35rem;font-weight:900;color:#fff;letter-spacing:1px;">'
            '&#x1F499; HEALTH<span style="color:#3d8eff;">HUB</span></div>'
            '<div style="display:flex;gap:32px;">'
            '<a href="#" style="color:#5a7099;text-decoration:none;font-size:.88rem;font-weight:500;">Home</a>'
            '<a href="#" style="color:#5a7099;text-decoration:none;font-size:.88rem;font-weight:500;">Services</a>'
            '<a href="#" style="color:#5a7099;text-decoration:none;font-size:.88rem;font-weight:500;">About</a>'
            '<a href="#" style="color:#5a7099;text-decoration:none;font-size:.88rem;font-weight:500;">Contact</a>'
            '</div></div>'
            '<div style="height:76px;"></div>',
            unsafe_allow_html=True)

        # ── HERO: text left + doctor image right ──────────────────
        hero_left, hero_right = st.columns([1.1, 0.9], gap="large")

        with hero_left:
            st.markdown(
                '<div style="position:relative;padding:52px 0 32px 6%;overflow:hidden;">'

                '<div style="position:absolute;width:500px;height:500px;border-radius:50%;'
                'background:radial-gradient(circle,rgba(61,142,255,.1) 0%,transparent 65%);'
                'top:-180px;left:-80px;pointer-events:none;"></div>'

                '<div style="display:inline-flex;align-items:center;gap:8px;'
                'background:rgba(61,142,255,.08);border:1px solid rgba(61,142,255,.2);'
                'border-radius:50px;padding:6px 16px;margin-bottom:26px;">'
                '<div style="width:6px;height:6px;border-radius:50%;background:#3d8eff;'
                'box-shadow:0 0 8px #3d8eff;animation:pulse 2s infinite;"></div>'
                '<span style="color:#3d8eff;font-size:.75rem;font-weight:600;letter-spacing:.5px;">'
                'AI-POWERED HEALTH PLATFORM</span></div>'

                '<div style="font-size:3.4rem;font-weight:900;line-height:1.08;color:#fff;'
                'margin-bottom:6px;">Your Health,</div>'

                '<div style="font-size:3.4rem;font-weight:900;line-height:1.08;'
                'background:linear-gradient(90deg,#3d8eff,#00d2ff);'
                '-webkit-background-clip:text;-webkit-text-fill-color:transparent;'
                'margin-bottom:22px;">Smarter Every Day.</div>'

                '<div style="font-size:1rem;color:#3a5278;line-height:1.8;'
                'max-width:480px;margin-bottom:0;">'
                'HealthHub combines AI-powered insights, real-time analytics and '
                'personalized recommendations to help you take full control of your well-being.'
                '</div>'
                '</div>',
                unsafe_allow_html=True)

        with hero_right:
            st.markdown(
                '<div style="display:flex;align-items:center;justify-content:center;'
                'padding:40px 4% 20px 0;position:relative;">'

                '<div style="position:absolute;width:360px;height:360px;border-radius:50%;'
                'background:radial-gradient(circle,rgba(61,142,255,.12) 0%,transparent 65%);'
                'pointer-events:none;"></div>'

                '<div style="position:relative;z-index:1;'
                'background:linear-gradient(145deg,#0d1b40,#091235);'
                'border:1px solid rgba(61,142,255,.22);border-radius:28px;'
                'padding:10px;box-shadow:0 12px 48px rgba(61,142,255,.15);overflow:hidden;">'

                '<img src="https://img.freepik.com/free-vector/doctor-character-background_1270-84.jpg"'
                ' style="width:100%;max-width:380px;border-radius:20px;display:block;" />'
                '</div>'
                '</div>',
                unsafe_allow_html=True)

        # ── SECTION HEADING ───────────────────────────────────────
        st.markdown(
            '<div style="text-align:center;padding:44px 6% 32px;">'
            '<div style="font-size:.72rem;font-weight:700;color:#3d8eff;'
            'letter-spacing:2px;text-transform:uppercase;margin-bottom:10px;">WHAT YOU GET</div>'
            '<div style="font-size:1.95rem;font-weight:800;color:#fff;margin-bottom:10px;">'
            'Everything you need to stay healthy</div>'
            '<div style="color:#2e4060;font-size:.88rem;max-width:440px;margin:0 auto;line-height:1.7;">'
            'One platform for tracking, analysis, AI coaching and reporting.</div>'
            '</div>',
            unsafe_allow_html=True)

        # ── FEATURE CARDS ROW 1 ───────────────────────────────────
        c1, c2, c3 = st.columns(3, gap="medium")

        with c1:
            st.markdown(
                '<div class="feat-card">'
                '<div style="position:absolute;top:-40px;right:-40px;width:110px;height:110px;'
                'border-radius:50%;background:radial-gradient(circle,rgba(61,142,255,.08) 0%,transparent 70%);"></div>'
                '<div style="width:48px;height:48px;border-radius:13px;margin-bottom:18px;'
                'background:rgba(61,142,255,.1);border:1px solid rgba(61,142,255,.2);'
                'display:flex;align-items:center;justify-content:center;font-size:1.3rem;">&#x1F4CA;</div>'
                '<div style="color:#fff;font-weight:700;font-size:1rem;margin-bottom:10px;">Real-time Analytics</div>'
                '<div style="color:#2e4060;font-size:.82rem;line-height:1.65;">'
                'Visualize steps, sleep, calories and heart rate with beautiful interactive charts updated in real time.</div>'
                '<div style="margin-top:18px;color:#3d8eff;font-size:.78rem;font-weight:600;">Learn more &#x2192;</div>'
                '</div>',
                unsafe_allow_html=True)

        with c2:
            st.markdown(
                '<div class="feat-card-hl">'
                '<div style="position:absolute;top:0;right:0;'
                'background:linear-gradient(135deg,#3d8eff,#1b5de0);'
                'font-size:.65rem;font-weight:700;color:#fff;'
                'padding:4px 13px;border-radius:0 20px 0 10px;letter-spacing:.5px;">MOST USED</div>'
                '<div style="position:absolute;top:-40px;right:-40px;width:130px;height:130px;'
                'border-radius:50%;background:radial-gradient(circle,rgba(61,142,255,.14) 0%,transparent 70%);"></div>'
                '<div style="width:48px;height:48px;border-radius:13px;margin-bottom:18px;'
                'background:rgba(61,142,255,.15);border:1px solid rgba(61,142,255,.28);'
                'display:flex;align-items:center;justify-content:center;font-size:1.3rem;">&#x1F916;</div>'
                '<div style="color:#fff;font-weight:700;font-size:1rem;margin-bottom:10px;">AI Health Assistant</div>'
                '<div style="color:#3a5278;font-size:.82rem;line-height:1.65;">'
                'Chat with a Gemini-powered AI coach that reads your data and gives personalized, actionable advice 24/7.</div>'
                '<div style="margin-top:18px;color:#3d8eff;font-size:.78rem;font-weight:600;">Learn more &#x2192;</div>'
                '</div>',
                unsafe_allow_html=True)

        with c3:
            st.markdown(
                '<div class="feat-card">'
                '<div style="position:absolute;top:-40px;right:-40px;width:110px;height:110px;'
                'border-radius:50%;background:radial-gradient(circle,rgba(61,142,255,.08) 0%,transparent 70%);"></div>'
                '<div style="width:48px;height:48px;border-radius:13px;margin-bottom:18px;'
                'background:rgba(61,142,255,.1);border:1px solid rgba(61,142,255,.2);'
                'display:flex;align-items:center;justify-content:center;font-size:1.3rem;">&#x1F4CB;</div>'
                '<div style="color:#fff;font-weight:700;font-size:1rem;margin-bottom:10px;">Instant Reports</div>'
                '<div style="color:#2e4060;font-size:.82rem;line-height:1.65;">'
                'Export detailed health reports in CSV, Excel or JSON with one click. Perfect for sharing with your doctor.</div>'
                '<div style="margin-top:18px;color:#3d8eff;font-size:.78rem;font-weight:600;">Learn more &#x2192;</div>'
                '</div>',
                unsafe_allow_html=True)

        st.markdown('<div style="height:18px;"></div>', unsafe_allow_html=True)

        # ── MINI CARDS ROW 2 ──────────────────────────────────────
        m1, m2, m3 = st.columns(3, gap="medium")

        with m1:
            st.markdown(
                '<div class="mini-card">'
                '<div style="width:44px;height:44px;border-radius:12px;flex-shrink:0;'
                'background:rgba(0,210,120,.08);border:1px solid rgba(0,210,120,.18);'
                'display:flex;align-items:center;justify-content:center;font-size:1.2rem;">&#x1F6E1;&#xFE0F;</div>'
                '<div>'
                '<div style="color:#fff;font-weight:700;font-size:.88rem;margin-bottom:3px;">Secure &amp; Private</div>'
                '<div style="color:#2e4060;font-size:.77rem;line-height:1.5;">Your data lives only on your machine.</div>'
                '</div></div>',
                unsafe_allow_html=True)

        with m2:
            st.markdown(
                '<div class="mini-card">'
                '<div style="width:44px;height:44px;border-radius:12px;flex-shrink:0;'
                'background:rgba(255,180,0,.08);border:1px solid rgba(255,180,0,.18);'
                'display:flex;align-items:center;justify-content:center;font-size:1.2rem;">&#x26A1;</div>'
                '<div>'
                '<div style="color:#fff;font-weight:700;font-size:.88rem;margin-bottom:3px;">Lightning Fast</div>'
                '<div style="color:#2e4060;font-size:.77rem;line-height:1.5;">Instant analysis, zero loading delays.</div>'
                '</div></div>',
                unsafe_allow_html=True)

        with m3:
            st.markdown(
                '<div class="mini-card">'
                '<div style="width:44px;height:44px;border-radius:12px;flex-shrink:0;'
                'background:rgba(180,100,255,.08);border:1px solid rgba(180,100,255,.18);'
                'display:flex;align-items:center;justify-content:center;font-size:1.2rem;">&#x1F3AF;</div>'
                '<div>'
                '<div style="color:#fff;font-weight:700;font-size:.88rem;margin-bottom:3px;">Goal Tracking</div>'
                '<div style="color:#2e4060;font-size:.77rem;line-height:1.5;">Set targets and track daily progress.</div>'
                '</div></div>',
                unsafe_allow_html=True)

        st.markdown('<div style="height:32px;"></div>', unsafe_allow_html=True)

        # ── CTA BUTTON (below cards) ───────────────────────────────
        _, btn_col, _ = st.columns([2, 1.2, 2])
        with btn_col:
            if st.button("Get Started Free  \u2192", use_container_width=True, key="landing_cta"):
                st.session_state.started = True
                st.rerun()

        # ── FOOTER ────────────────────────────────────────────────
        st.markdown(
            '<div style="border-top:1px solid #0a1020;margin:28px 6% 0;padding:22px 0;'
            'display:flex;justify-content:space-between;align-items:center;">'
            '<div style="font-size:.95rem;font-weight:800;color:#fff;letter-spacing:1px;">'
            '&#x1F499; HEALTH<span style="color:#3d8eff;">HUB</span></div>'
            '<div style="color:#1e2e48;font-size:.76rem;">'
            '&copy; 2026 HealthHub. Built for your health.</div>'
            '</div>',
            unsafe_allow_html=True)

        return


    # ── SESSION STATE ──────────────────────────────────────────────
    if 'auth_tab' not in st.session_state:
        st.session_state.auth_tab = 'login'
    if 'auth_msg' not in st.session_state:
        st.session_state.auth_msg = ('', '')

    is_login = st.session_state.auth_tab == 'login'
    is_reset = st.session_state.reset_mode

    # ── HIDE STREAMLIT CHROME ──────────────────────────────────────
    st.markdown("""
    <style>
        [data-testid="stSidebar"]{display:none!important}
        footer,header{display:none!important}
        #MainMenu{visibility:hidden}
        .block-container{padding-top:1rem!important}

        /* Input fields */
        .stTextInput label,.stNumberInput label{
            color:#3a5278!important;font-size:.72rem!important;
            font-weight:700!important;text-transform:uppercase!important;
            letter-spacing:1px!important}
        .stTextInput>div>div>input,.stNumberInput>div>div>input{
            background:#0c1020!important;border:1.5px solid #1a2540!important;
            border-radius:10px!important;color:#d8e4ff!important;
            font-size:.92rem!important;height:46px!important}
        .stTextInput>div>div>input:focus,.stNumberInput>div>div>input:focus{
            border-color:#3d8eff!important;
            box-shadow:0 0 0 3px rgba(61,142,255,.12)!important}
        .stTextInput>div>div>input::placeholder{color:#1e2e48!important}

        /* Submit button */
        .stFormSubmitButton>button{
            background:linear-gradient(135deg,#3d8eff,#1b5de0)!important;
            color:#fff!important;border:none!important;
            border-radius:11px!important;height:48px!important;
            font-size:.94rem!important;font-weight:700!important;
            box-shadow:0 4px 18px rgba(61,142,255,.3)!important;
            margin-top:6px!important}
        .stFormSubmitButton>button:hover{
            transform:translateY(-2px)!important;
            box-shadow:0 7px 24px rgba(61,142,255,.44)!important}

        /* Ghost buttons */
        .stButton>button{
            background:transparent!important;color:#3d8eff!important;
            border:1.5px solid #1a2540!important;border-radius:10px!important;
            height:44px!important;font-size:.86rem!important;font-weight:600!important}
        .stButton>button:hover{
            border-color:#3d8eff!important;
            background:rgba(61,142,255,.05)!important}

        /* Override primary tab buttons */
        [data-testid="stBaseButton-primary"]{
            background:linear-gradient(135deg,#3d8eff,#1b5de0)!important;
            color:#fff!important;border:none!important;
            border-radius:9px!important;font-size:.83rem!important;
            font-weight:600!important;height:34px!important;
            box-shadow:0 3px 10px rgba(61,142,255,.3)!important}
        [data-testid="stBaseButton-secondary"]{
            background:transparent!important;color:#2e4060!important;
            border:1.5px solid #141c30!important;border-radius:9px!important;
            font-size:.83rem!important;font-weight:600!important;height:34px!important}

        /* Alerts */
        .stAlert{border-radius:10px!important;font-size:.83rem!important}

        /* Number input steppers */
        .stNumberInput button{height:22px!important;border-radius:5px!important}

        /* Right column gets dark background */
        div[data-testid="column"]:nth-child(2){
            background:#070a14!important;
            border-left:1px solid #0f1628!important;
            border-radius:0 16px 16px 0!important;
            padding:40px 44px!important}
    </style>
    """, unsafe_allow_html=True)

    # ── SPLIT LAYOUT ──────────────────────────────────────────────
    left_col, right_col = st.columns([1.1, 0.9])

    # ─── LEFT PANEL: pure inline-styled HTML (no CSS classes) ─────
    with left_col:
        st.markdown("""
        <div style="background:linear-gradient(150deg,#0b1640 0%,#060c1f 55%,#0c1535 100%);
                    padding:52px 44px;min-height:80vh;
                    border-radius:16px 0 0 16px;position:relative;overflow:hidden;">

          <!-- Glow orbs -->
          <div style="position:absolute;width:380px;height:380px;border-radius:50%;
               background:radial-gradient(circle,rgba(61,142,255,.14) 0%,transparent 68%);
               top:-110px;right:-110px;pointer-events:none;"></div>
          <div style="position:absolute;width:260px;height:260px;border-radius:50%;
               background:radial-gradient(circle,rgba(0,190,255,.07) 0%,transparent 68%);
               bottom:-65px;left:-65px;pointer-events:none;"></div>

          <!-- Logo -->
          <div style="font-size:1.5rem;font-weight:900;color:#fff;letter-spacing:1.5px;margin-bottom:8px;">
            &#x1F499; HEALTH<span style="color:#3d8eff;">HUB</span>
          </div>
          <div style="color:#3a5278;font-size:.95rem;line-height:1.75;margin-bottom:48px;max-width:300px;">
            Your intelligent personal health companion.<br>Track, analyze, and improve every day.
          </div>

          <!-- Feature 1 -->
          <div style="display:flex;align-items:flex-start;gap:16px;margin-bottom:26px;">
            <div style="width:44px;height:44px;border-radius:12px;flex-shrink:0;
                 background:rgba(61,142,255,.09);border:1px solid rgba(61,142,255,.2);
                 display:flex;align-items:center;justify-content:center;font-size:1.2rem;">&#x1F4CA;</div>
            <div>
              <div style="color:#c8d8f5;font-weight:700;font-size:.88rem;margin-bottom:3px;">Real-time Analytics</div>
              <div style="color:#2e4060;font-size:.79rem;line-height:1.55;">Interactive charts across all your key health metrics.</div>
            </div>
          </div>

          <!-- Feature 2 -->
          <div style="display:flex;align-items:flex-start;gap:16px;margin-bottom:26px;">
            <div style="width:44px;height:44px;border-radius:12px;flex-shrink:0;
                 background:rgba(61,142,255,.09);border:1px solid rgba(61,142,255,.2);
                 display:flex;align-items:center;justify-content:center;font-size:1.2rem;">&#x1F916;</div>
            <div>
              <div style="color:#c8d8f5;font-weight:700;font-size:.88rem;margin-bottom:3px;">AI Health Assistant</div>
              <div style="color:#2e4060;font-size:.79rem;line-height:1.55;">24/7 personalized advice powered by Gemini AI.</div>
            </div>
          </div>

          <!-- Feature 3 -->
          <div style="display:flex;align-items:flex-start;gap:16px;margin-bottom:26px;">
            <div style="width:44px;height:44px;border-radius:12px;flex-shrink:0;
                 background:rgba(61,142,255,.09);border:1px solid rgba(61,142,255,.2);
                 display:flex;align-items:center;justify-content:center;font-size:1.2rem;">&#x1F6E1;&#xFE0F;</div>
            <div>
              <div style="color:#c8d8f5;font-weight:700;font-size:.88rem;margin-bottom:3px;">Secure &amp; Private</div>
              <div style="color:#2e4060;font-size:.79rem;line-height:1.55;">Your data stays local, encrypted on your machine.</div>
            </div>
          </div>

          <!-- Feature 4 -->
          <div style="display:flex;align-items:flex-start;gap:16px;margin-bottom:26px;">
            <div style="width:44px;height:44px;border-radius:12px;flex-shrink:0;
                 background:rgba(61,142,255,.09);border:1px solid rgba(61,142,255,.2);
                 display:flex;align-items:center;justify-content:center;font-size:1.2rem;">&#x1F4CB;</div>
            <div>
              <div style="color:#c8d8f5;font-weight:700;font-size:.88rem;margin-bottom:3px;">Instant Reports</div>
              <div style="color:#2e4060;font-size:.79rem;line-height:1.55;">Export health reports in CSV, Excel or JSON instantly.</div>
            </div>
          </div>

        </div>
        """, unsafe_allow_html=True)

    # ─── RIGHT PANEL: all Streamlit widgets ───────────────────────
    with right_col:

        # Auto-redirect after successful registration
        if st.session_state.get("redirect_to_login"):
            st.session_state.redirect_to_login = False
            time.sleep(1.5)
            st.rerun()

        # Tab switcher — 2 small buttons
        tc1, tc2, tc3 = st.columns([1, 1, 2])
        with tc1:
            if st.button("Login", key="tab_login",
                         type="primary" if is_login else "secondary",
                         use_container_width=True):
                st.session_state.auth_tab = 'login'
                st.session_state.reset_mode = False
                st.session_state.auth_msg = ('', '')
                st.rerun()
        with tc2:
            if st.button("Register", key="tab_reg",
                         type="primary" if not is_login else "secondary",
                         use_container_width=True):
                st.session_state.auth_tab = 'register'
                st.session_state.auth_msg = ('', '')
                st.rerun()

        st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)

        # ── SHOW FEEDBACK MESSAGE ──
        msg_type, msg_text = st.session_state.auth_msg
        if msg_text:
            colors = {
                'err':  ('#ff6b6b', 'rgba(255,60,60,.08)',  'rgba(255,60,60,.15)'),
                'warn': ('#ffc800', 'rgba(255,200,0,.08)',  'rgba(255,200,0,.15)'),
                'ok':   ('#00d278', 'rgba(0,210,120,.08)', 'rgba(0,210,120,.15)'),
            }
            c, bg, border = colors.get(msg_type, ('#fff','transparent','transparent'))
            st.markdown(
                f'<div style="background:{bg};border:1px solid {border};border-radius:10px;'
                f'padding:10px 14px;color:{c};font-size:.83rem;margin-bottom:14px;">{msg_text}</div>',
                unsafe_allow_html=True)

        # ── HEADINGS ──
        if is_login and not is_reset:
            st.markdown("<div style='font-size:1.7rem;font-weight:800;color:#fff;margin-bottom:4px;'>Welcome back &#x1F44B;</div>", unsafe_allow_html=True)
            st.markdown("<div style='color:#2e4060;font-size:.83rem;margin-bottom:22px;'>Sign in to your HealthHub account to continue.</div>", unsafe_allow_html=True)
        elif is_login and is_reset:
            st.markdown("<div style='font-size:1.7rem;font-weight:800;color:#fff;margin-bottom:4px;'>Reset Password &#x1F511;</div>", unsafe_allow_html=True)
            st.markdown("<div style='color:#2e4060;font-size:.83rem;margin-bottom:22px;'>Enter your registered email and set a new password.</div>", unsafe_allow_html=True)
        else:
            st.markdown("<div style='font-size:1.7rem;font-weight:800;color:#fff;margin-bottom:4px;'>Create account &#x2728;</div>", unsafe_allow_html=True)
            st.markdown("<div style='color:#2e4060;font-size:.83rem;margin-bottom:22px;'>Fill in your details to get started with HealthHub.</div>", unsafe_allow_html=True)

        # ─── LOGIN FORM ───────────────────────────────────────────
        if is_login and not is_reset:
            # Show hint banner when switching accounts
            switch_hint = st.session_state.get('switch_email_hint', '')
            if switch_hint:
                st.info(f"🔄 Switching account — enter password for **{switch_hint}**")

            with st.form("login_form"):
                login_email = st.text_input("Email Address", value=switch_hint, placeholder="you@gmail.com", key="lf_email")
                login_pw    = st.text_input("Password", type="password", placeholder="Enter your password", key="lf_pw")
                login_btn   = st.form_submit_button("Sign In →", use_container_width=True)

            if login_btn:
                if login_email and login_pw:
                    user = authenticate(login_email, login_pw)
                    if user:
                        st.session_state.health_data  = pd.DataFrame()
                        st.session_state.chat_history = []
                        st.session_state.logged_in    = True
                        st.session_state.user_info    = user
                        st.session_state.auth_msg     = ('', '')
                        st.session_state.pop('switch_email_hint', None)
                        st.rerun()
                    else:
                        st.session_state.auth_msg = ('err', '&#x274C; Invalid email or password.')
                        st.rerun()
                else:
                    st.session_state.auth_msg = ('warn', '&#x26A0;&#xFE0F; Please fill in both fields.')
                    st.rerun()

            st.markdown("<div style='display:flex;align-items:center;gap:12px;margin:14px 0;"
                        "color:#1a2540;'><div style='flex:1;height:1px;background:#0f1628'></div>"
                        "<span style='font-size:.75rem;'>or</span>"
                        "<div style='flex:1;height:1px;background:#0f1628'></div></div>",
                        unsafe_allow_html=True)
            if st.button("Forgot your password?", key="forgot_btn", use_container_width=True):
                st.session_state.reset_mode = True
                st.session_state.auth_msg = ('', '')
                st.rerun()

        # ─── RESET PASSWORD FORM ──────────────────────────────────
        elif is_login and is_reset:
            with st.form("reset_form"):
                r_email = st.text_input("Registered Email", placeholder="you@gmail.com")
                r_new   = st.text_input("New Password", type="password", placeholder="Min 8 characters")
                r_conf  = st.text_input("Confirm Password", type="password", placeholder="Re-enter password")
                r_btn   = st.form_submit_button("Update Password →", use_container_width=True)

            if r_btn:
                if r_new == r_conf and len(r_new) >= 8:
                    if update_password(r_email, r_new):
                        st.session_state.auth_msg = ('ok', '&#x2705; Password updated! Please sign in.')
                        st.session_state.reset_mode = False
                        st.rerun()
                    else:
                        st.session_state.auth_msg = ('err', '&#x274C; Email not found.')
                        st.rerun()
                else:
                    st.session_state.auth_msg = ('err', '&#x274C; Passwords must match and be 8+ characters.')
                    st.rerun()

            if st.button("Back to Login", key="back_login", use_container_width=True):
                st.session_state.reset_mode = False
                st.session_state.auth_msg = ('', '')
                st.rerun()

        # ─── REGISTER FORM ────────────────────────────────────────
        else:
            # Country code config: name -> (dial_code, required_digits)
            COUNTRY_CODES = {
                "🇮🇳 India (+91)":           ("+91",  10),
                "🇺🇸 USA (+1)":              ("+1",   10),
                "🇬🇧 UK (+44)":              ("+44",  10),
                "🇨🇦 Canada (+1)":           ("+1",   10),
                "🇦🇺 Australia (+61)":       ("+61",   9),
                "🇩🇪 Germany (+49)":         ("+49",  10),
                "🇫🇷 France (+33)":          ("+33",   9),
                "🇯🇵 Japan (+81)":           ("+81",  10),
                "🇨🇳 China (+86)":           ("+86",  11),
                "🇧🇷 Brazil (+55)":          ("+55",  11),
                "🇿🇦 South Africa (+27)":    ("+27",   9),
                "🇸🇬 Singapore (+65)":       ("+65",   8),
                "🇦🇪 UAE (+971)":            ("+971",  9),
                "🇸🇦 Saudi Arabia (+966)":   ("+966",  9),
                "🇳🇬 Nigeria (+234)":        ("+234", 10),
                "🇵🇰 Pakistan (+92)":        ("+92",  10),
                "🇧🇩 Bangladesh (+880)":     ("+880", 10),
                "🇲🇾 Malaysia (+60)":        ("+60",   9),
                "🇵🇭 Philippines (+63)":     ("+63",  10),
                "🇮🇩 Indonesia (+62)":       ("+62",  10),
            }

            with st.form("reg_form"):
                reg_name  = st.text_input("Full Name",     placeholder="John Doe",     key="rf_name")
                reg_email = st.text_input("Email Address", placeholder="you@gmail.com", key="rf_email")
                rc1, rc2, rc3, rc4 = st.columns(4)
                with rc1: 
                    reg_gender = st.selectbox("Gender", ["Male", "Female", "Other", "Prefer not to say"], key="rf_gen")
                with rc2: 
                    reg_age    = st.number_input("Age", 10, 100, 25, key="rf_age")
                with rc3: 
                    reg_height = st.number_input("Height (cm)", 100, 250, 175, key="rf_ht")
                with rc4: 
                    reg_weight = st.number_input("Weight (kg)", 30, 200, 70, key="rf_wt")

                ph_col1, ph_col2 = st.columns([1, 2])
                with ph_col1:
                    reg_country = st.selectbox(
                        "Country",
                        options=list(COUNTRY_CODES.keys()),
                        index=0,
                        key="rf_country"
                    )
                dial_code, required_digits = COUNTRY_CODES[reg_country]
                with ph_col2:
                    reg_phone = st.text_input(
                        f"Phone Number ({required_digits} digits)",
                        placeholder="0" * required_digits,
                        key="rf_ph"
                    )
                st.caption(f"ℹ️ Dial code: **{dial_code}** · Enter exactly **{required_digits}** digits (without country code)")

                reg_pw  = st.text_input("Password", type="password",
                                        placeholder="8+ chars, 1 number and 1 symbol", key="rf_pw")
                reg_btn = st.form_submit_button("Create Account →", use_container_width=True)

            if reg_btn:
                if not all([reg_name, reg_email, reg_phone, reg_pw]):
                    st.session_state.auth_msg = ('warn', '&#x26A0;&#xFE0F; Please fill in all fields.')
                else:
                    dial_code, required_digits = COUNTRY_CODES[reg_country]
                    domains     = [r"@gmail\.com$", r"@outlook\.com$", r"@icloud\.com$", r"@yahoo\.com$"]
                    valid_email = any(re.search(d, reg_email.lower()) for d in domains)
                    valid_phone = reg_phone.isdigit() and len(reg_phone) == required_digits
                    pass_rx     = r"^(?=.*[A-Za-z])(?=.*\d)(?=.*[@$!%*#?&])[A-Za-z\d@$!%*#?&]{8,}$"
                    valid_pw    = re.match(pass_rx, reg_pw)

                    full_phone  = f"{dial_code}{reg_phone}"   # store with country code

                    if not valid_email:
                        st.session_state.auth_msg = ('err', '&#x274C; Use a Gmail, Outlook, Yahoo or iCloud address.')
                    elif not valid_phone:
                        st.session_state.auth_msg = ('err', f'&#x274C; Phone must be exactly {required_digits} digits for {reg_country.split("(")[0].strip()}.')
                    elif not valid_pw:
                        st.session_state.auth_msg = ('err', '&#x274C; Password needs 8+ chars, a number and a symbol.')
                    elif save_user(reg_name, reg_email, full_phone, reg_pw, reg_age, reg_height, reg_weight, reg_gender):
                        st.session_state.auth_msg = ('ok', '&#x2705; Registration successful! Redirecting to login...')
                        st.session_state.auth_tab = 'login'
                        st.session_state.redirect_to_login = True
                    else:
                        st.session_state.auth_msg = ('err', '&#x274C; That email is already registered.')
                st.rerun()

def display_sidebar_profile():
    with st.sidebar:
        profile   = st.session_state.get("active_profile", {})
        user      = st.session_state.user_info
        seed      = profile.get("avatar_seed", AVATAR_OPTIONS[0][1])
        bg        = profile.get("avatar_bg",   AVATAR_OPTIONS[0][2])
        name      = profile.get("name",   user.get("name",   "User"))
        height    = profile.get("height", user.get("height", 0))
        weight    = profile.get("weight", user.get("weight", 0))
        img       = avatar_url(seed, bg, 80)
        menu_open = st.session_state.get("profile_menu_open", False)

        try:
            bmi = round(float(weight) / ((float(height) / 100) ** 2), 1)
            bmi_label = f"BMI {bmi} · {'Healthy' if 18.5<=bmi<=24.9 else ('Underweight' if bmi<18.5 else 'Overweight')}"
        except Exception:
            bmi_label = ""

        # Show avatar image (52px circle via HTML)
        st.markdown(f"""
            <img src="{img}" style="
                width:52px; height:52px; border-radius:50%;
                border:2.5px solid {bg}; background:{bg}; padding:2px;
                display:block; margin-bottom:4px;">
        """, unsafe_allow_html=True)

        # Single small toggle button below the avatar
        chevron = "▲ hide" if menu_open else "▼ menu"
        if st.button(chevron, key="avatar_toggle_btn", use_container_width=False):
            st.session_state.profile_menu_open = not menu_open
            st.rerun()

        # Dropdown menu when open
        if menu_open:
            st.markdown(f"""
            <div style="background:#0d1120; border:1px solid rgba(61,142,255,0.3);
                        border-radius:12px; overflow:hidden; margin-top:4px;
                        box-shadow:0 8px 24px rgba(0,0,0,0.5);">
                <div style="display:flex;align-items:center;gap:10px;
                            padding:12px 14px;
                            border-bottom:1px solid rgba(255,255,255,0.07);">
                    <img src="{img}" style="width:36px;height:36px;border-radius:50%;
                        border:2px solid {bg};background:{bg};padding:2px;flex-shrink:0;">
                    <div>
                        <div style="color:white;font-weight:700;font-size:0.88rem;">{name}</div>
                        <div style="color:#5a7099;font-size:0.7rem;">{bmi_label}</div>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            if st.button("✏️  Edit Profile",   key="pmenu_edit",   use_container_width=True):
                st.session_state.profile_menu_open = False
                email_key = get_user_email(user)
                if email_key:
                    profiles = get_profiles(email_key)
                    pid   = profile.get("id")
                    p_idx = next((i for i, p in enumerate(profiles) if p.get("id") == pid), None)
                    if p_idx is not None:
                        st.session_state.editing_profile_idx = p_idx
                        st.session_state.show_edit_profile   = True
                        st.session_state.avatar_picker_idx   = next(
                            (j for j, a in enumerate(AVATAR_OPTIONS) if a[1] == seed), 0)
                        sync_profile_session(profile)
                        st.session_state.profile_selected    = False
                        st.session_state.profile_manage_mode = False
                st.rerun()

            if st.button("🔄  Switch Profile", key="pmenu_switch", use_container_width=True):
                st.session_state.profile_menu_open = False
                sync_profile_session(profile)
                st.session_state.profile_selected    = False
                st.session_state.active_profile      = None
                st.session_state.profile_manage_mode = False
                st.rerun()

            st.markdown("---")

            if st.button("🚪  Logout",          key="pmenu_logout", use_container_width=True):
                for key in list(st.session_state.keys()):
                    del st.session_state[key]
                st.rerun()

        st.markdown("---")


def display_chat_sidebar():
    """Renders the chat history list and new chat button in the sidebar."""
    with st.sidebar:
        st.markdown("### 💬 Chats")

        # Top action row: New Chat + Attach Files side by side
        col_new, col_attach = st.columns([0.65, 0.35])
        with col_new:
            if st.button("＋ New Chat", use_container_width=True, type="primary"):
                existing = list(st.session_state.all_chats.keys())
                idx = len(existing) + 1
                new_id = f"Chat {idx}"
                while new_id in st.session_state.all_chats:
                    idx += 1
                    new_id = f"Chat {idx}"
                st.session_state.all_chats[new_id] = []
                st.session_state.current_chat_id = new_id
                st.session_state.active_tab = "Health Assistant"
                st.rerun()
        with col_attach:
            with st.popover("📎", help="Attach files"):
                uploaded_files = st.file_uploader(
                    "Upload lab reports or health photos",
                    accept_multiple_files=True,
                    key="assistant_file_uploader",
                    label_visibility="collapsed"
                )
                if uploaded_files:
                    st.success(f"✅ {len(uploaded_files)} file(s) ready")

        st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)

        # List all chats, most recent first
        chat_ids = list(reversed(list(st.session_state.all_chats.keys())))
        current = st.session_state.get("current_chat_id", "Chat 1")

        for chat_id in chat_ids:
            history = st.session_state.all_chats[chat_id]
            preview = "Empty chat"
            for msg in history:
                if msg["role"] == "user":
                    preview = msg["content"][:22] + ("..." if len(msg["content"]) > 22 else "")
                    break

            is_active = chat_id == current
            label = f"{'🔵' if is_active else '💬'} {preview}"

            col_btn, col_del = st.columns([0.82, 0.18])
            with col_btn:
                if st.button(
                    label,
                    key=f"open_{chat_id}",
                    use_container_width=True,
                    type="primary" if is_active else "secondary"
                ):
                    st.session_state.current_chat_id = chat_id
                    st.session_state.active_tab = "Health Assistant"
                    st.rerun()
            with col_del:
                if len(st.session_state.all_chats) > 1:
                    if st.button("🗑", key=f"del_{chat_id}", help=f"Delete {chat_id}"):
                        del st.session_state.all_chats[chat_id]
                        if st.session_state.current_chat_id == chat_id:
                            st.session_state.current_chat_id = list(st.session_state.all_chats.keys())[0]
                        st.rerun()

def display_bmi_calculator():
    user = st.session_state.user_info
    height_m = user['height'] / 100
    bmi = round(user['weight'] / (height_m ** 2), 1)
    
    if bmi < 18.5: status, color = "Underweight", "#ffcc00"
    elif 18.5 <= bmi <= 24.9: status, color = "Healthy", "#00cc66"
    else: status, color = "Overweight", "#ff3333"
    
    st.sidebar.markdown(f"""
    <div style="background: rgba(128,128,128,0.1); padding: 15px; border-radius: 15px; text-align: center; border: 1px solid rgba(255,255,255,0.1);">
        <p style="margin:0; font-size: 0.8rem; color: gray;">BMI SCORE</p>
        <h2 style="color: {color}; margin:0;">{bmi}</h2>
        <p style="font-size: 0.9rem; font-weight: bold;">{status}</p>
    </div>
    """, unsafe_allow_html=True)
        
        

def display_exercise_plan():
    st.markdown("<h2 class='sub-header'>🏋️ Exercise Plan</h2>", unsafe_allow_html=True)

    # ── DETAILED EXERCISE DATA ─────────────────────────────────────────────
    WEEKLY_PLAN = {
        0: {
            "theme": "💪 Upper Body Strength", "color": "#3366ff",
            "exercises": [
                {
                    "name": "Push-Ups", "sets": "4 sets × 15 reps", "rest": "60s rest",
                    "timer": 60, "muscle": "Chest · Triceps · Shoulders",
                    "difficulty": "Beginner", "calories": "~8 kcal/set",
                    "youtube_id": "IODxDxX7oi4",
                    "how_to": [
                        "Start in a high plank — hands shoulder-width apart, body in a straight line from head to heel.",
                        "Engage your core and glutes so your hips don't sag or pike up.",
                        "Slowly lower your chest to within 2 cm of the floor, elbows at ~45° from your sides.",
                        "Push through your palms explosively to return to the start position.",
                        "Exhale on the way up, inhale on the way down. That is one rep."
                    ],
                    "common_mistakes": ["Flared elbows (strain on shoulders)", "Sagging hips", "Partial range of motion"],
                    "tip": "Keep core tight, chest to floor"
                },
                {
                    "name": "Dumbbell Shoulder Press", "sets": "3 sets × 12 reps", "rest": "75s rest",
                    "timer": 75, "muscle": "Deltoids · Triceps · Upper Traps",
                    "difficulty": "Intermediate", "calories": "~7 kcal/set",
                    "youtube_id": "qEwKCR5JCog",
                    "how_to": [
                        "Sit on a bench or stand with feet shoulder-width apart. Hold dumbbells at shoulder height, palms facing forward.",
                        "Brace your core — avoid arching your lower back.",
                        "Press the dumbbells straight up until your arms are almost fully extended (soft elbows, not locked).",
                        "Slowly lower back to shoulder level over 2–3 seconds.",
                        "Keep your wrists stacked over your elbows throughout the movement."
                    ],
                    "common_mistakes": ["Locking elbows at top", "Excessive lower back arch", "Using momentum to press"],
                    "tip": "Don't lock elbows at the top"
                },
                {
                    "name": "Bent-Over Rows", "sets": "4 sets × 10 reps", "rest": "75s rest",
                    "timer": 75, "muscle": "Lats · Rhomboids · Rear Delts · Biceps",
                    "difficulty": "Intermediate", "calories": "~9 kcal/set",
                    "youtube_id": "FWJR5Ve8bnQ",
                    "how_to": [
                        "Stand with feet hip-width, hold a barbell or dumbbells with an overhand grip.",
                        "Hinge forward at the hips until your torso is nearly parallel to the floor — keep your back flat.",
                        "Let the weight hang straight down from your shoulders.",
                        "Pull the weight towards your lower ribcage, squeezing your shoulder blades together at the top.",
                        "Lower slowly and under control. Do not let your back round at any point."
                    ],
                    "common_mistakes": ["Rounding the lower back", "Using momentum / swinging", "Pulling to the chest instead of ribs"],
                    "tip": "Squeeze shoulder blades together"
                },
                {
                    "name": "Tricep Dips", "sets": "3 sets × 12 reps", "rest": "60s rest",
                    "timer": 60, "muscle": "Triceps · Anterior Deltoid · Chest",
                    "difficulty": "Beginner", "calories": "~6 kcal/set",
                    "youtube_id": "0326dy_-CzM",
                    "how_to": [
                        "Grip parallel bars or the edge of a sturdy bench, arms fully extended, shoulders down.",
                        "Lean slightly forward (about 10–15°) to target the triceps.",
                        "Bend your elbows to lower your body until your upper arms are parallel to the floor.",
                        "Press back up to the start position, squeezing your triceps at lockout.",
                        "Keep elbows pointing straight back — not flared out to the sides."
                    ],
                    "common_mistakes": ["Elbows flaring outward", "Dipping too deep (shoulder strain)", "Shoulders shrugging up"],
                    "tip": "Keep elbows pointing straight back"
                },
                {
                    "name": "Bicep Curls", "sets": "3 sets × 12 reps", "rest": "60s rest",
                    "timer": 60, "muscle": "Biceps Brachii · Brachialis",
                    "difficulty": "Beginner", "calories": "~5 kcal/set",
                    "youtube_id": "ykJmrZ5v0Oo",
                    "how_to": [
                        "Stand with feet shoulder-width, hold dumbbells with supinated grip (palms facing forward).",
                        "Pin your elbows to your sides — they should stay stationary throughout.",
                        "Curl the weight upward in a controlled arc until your forearms touch your biceps.",
                        "Squeeze hard at the top for 1 second.",
                        "Lower slowly over 3 seconds — the eccentric phase builds the most muscle."
                    ],
                    "common_mistakes": ["Swinging the body for momentum", "Elbows drifting forward", "Rushing the lowering phase"],
                    "tip": "No swinging, slow on the way down"
                },
                {
                    "name": "Plank Hold", "sets": "3 sets × 45 seconds", "rest": "45s rest",
                    "timer": 45, "muscle": "Transverse Abdominis · Obliques · Glutes",
                    "difficulty": "Beginner", "calories": "~4 kcal/set",
                    "youtube_id": "pSHjTRCQxIw",
                    "how_to": [
                        "Get into a forearm plank — elbows under shoulders, forearms flat on the floor.",
                        "Squeeze your glutes and brace your abs as if you're about to be punched.",
                        "Your body should form a perfectly straight line from head to heels.",
                        "Keep your neck neutral — look at the floor, not forward.",
                        "Breathe steadily. Hold for the full 45 seconds without letting hips drop."
                    ],
                    "common_mistakes": ["Hips sagging or piking", "Holding breath", "Looking up (neck strain)"],
                    "tip": "Hips level, breathe steadily"
                },
            ]
        },
        1: {
            "theme": "🦵 Lower Body Power", "color": "#00cc66",
            "exercises": [
                {
                    "name": "Barbell Squats", "sets": "4 sets × 12 reps", "rest": "90s rest",
                    "timer": 90, "muscle": "Quads · Glutes · Hamstrings · Core",
                    "difficulty": "Intermediate", "calories": "~12 kcal/set",
                    "youtube_id": "bEv6CCg2BC8",
                    "how_to": [
                        "Position the bar across your upper traps (high bar) or rear delts (low bar). Step out to shoulder-width stance.",
                        "Take a deep breath into your belly and brace your core hard before descending.",
                        "Push your knees out in line with your toes as you squat down — aim for hips below parallel.",
                        "Drive up through your heels, maintaining a neutral spine the entire way.",
                        "Keep your chest up and avoid caving your knees inward on the ascent."
                    ],
                    "common_mistakes": ["Knees caving inward", "Heels rising off the floor", "Chest collapsing forward"],
                    "tip": "Knees track over toes, chest up"
                },
                {
                    "name": "Romanian Deadlifts", "sets": "3 sets × 10 reps", "rest": "90s rest",
                    "timer": 90, "muscle": "Hamstrings · Glutes · Lower Back",
                    "difficulty": "Intermediate", "calories": "~10 kcal/set",
                    "youtube_id": "JCXUYuzwNrM",
                    "how_to": [
                        "Stand holding a barbell or dumbbells at hip height with an overhand grip, feet hip-width apart.",
                        "Hinge at the hips — push them back as if touching a wall behind you.",
                        "Lower the weight along your legs, keeping it close to your body, until you feel a deep stretch in your hamstrings.",
                        "Drive your hips forward to return to standing, squeezing your glutes at the top.",
                        "Maintain a flat back throughout — do not round your lumbar spine."
                    ],
                    "common_mistakes": ["Rounding the lower back", "Bending knees too much (turns into a squat)", "Bar drifting away from body"],
                    "tip": "Hinge at hips, slight knee bend"
                },
                {
                    "name": "Walking Lunges", "sets": "3 sets × 20 steps", "rest": "60s rest",
                    "timer": 60, "muscle": "Quads · Glutes · Hamstrings · Balance",
                    "difficulty": "Beginner", "calories": "~8 kcal/set",
                    "youtube_id": "L8fvypPrzzs",
                    "how_to": [
                        "Stand tall with feet together. Step forward with your right foot — a long stride.",
                        "Lower your back knee toward the floor, stopping about 2 cm above it.",
                        "Your front shin should be vertical, front knee directly over your ankle.",
                        "Drive through your front heel to bring your back foot forward into the next step.",
                        "Keep your torso upright and avoid letting your front knee track past your toes."
                    ],
                    "common_mistakes": ["Front knee past toes", "Torso leaning forward", "Short stride (not enough depth)"],
                    "tip": "Long stride, back knee near floor"
                },
                {
                    "name": "Calf Raises", "sets": "4 sets × 20 reps", "rest": "45s rest",
                    "timer": 45, "muscle": "Gastrocnemius · Soleus",
                    "difficulty": "Beginner", "calories": "~4 kcal/set",
                    "youtube_id": "gwLzBJYoWlI",
                    "how_to": [
                        "Stand on the edge of a step (or flat floor), feet hip-width, balls of feet on the edge.",
                        "Let your heels drop as low as possible to get a full stretch in the calf.",
                        "Rise up onto your tiptoes as high as possible, squeezing the calves at the top.",
                        "Hold the peak contraction for 1 second.",
                        "Lower slowly over 3 seconds back to the start position."
                    ],
                    "common_mistakes": ["Skipping the full range of motion", "Bouncing at the bottom", "Too fast — no time under tension"],
                    "tip": "Full range of motion, slow eccentric"
                },
                {
                    "name": "Glute Bridges", "sets": "3 sets × 15 reps", "rest": "60s rest",
                    "timer": 60, "muscle": "Glutes · Hamstrings · Lower Back",
                    "difficulty": "Beginner", "calories": "~5 kcal/set",
                    "youtube_id": "wPM8icPu6H8",
                    "how_to": [
                        "Lie on your back with knees bent, feet flat on the floor about hip-width apart.",
                        "Place your arms flat by your sides for stability.",
                        "Drive through your heels to lift your hips off the ground until your body forms a straight line from knees to shoulders.",
                        "Squeeze your glutes hard at the top and hold for 2 seconds.",
                        "Lower slowly back to the floor. Do not let your lower back hyperextend."
                    ],
                    "common_mistakes": ["Pushing through toes instead of heels", "Not fully extending at the top", "Lower back arching excessively"],
                    "tip": "Drive through heels, squeeze at top"
                },
                {
                    "name": "Box Step-Ups", "sets": "3 sets × 12 reps each leg", "rest": "60s rest",
                    "timer": 60, "muscle": "Quads · Glutes · Single-Leg Stability",
                    "difficulty": "Beginner", "calories": "~7 kcal/set",
                    "youtube_id": "dQqApCGd5Ss",
                    "how_to": [
                        "Stand in front of a box or bench (knee-height or slightly lower). Place your entire right foot on top.",
                        "Press through your right heel — do NOT push off your back foot.",
                        "Bring your left foot up to stand on the box. Fully extend your right hip and knee.",
                        "Step back down with your left foot first, then your right — controlled descent.",
                        "Complete all reps on one leg before switching."
                    ],
                    "common_mistakes": ["Pushing off the back foot (cheating)", "Leaning forward excessively", "Rushing down — always control the descent"],
                    "tip": "Full foot on box, push through heel"
                },
            ]
        },
        2: {
            "theme": "🧘 Active Recovery & Mobility", "color": "#9933ff",
            "exercises": [
                {
                    "name": "Light Yoga Flow", "sets": "20 minutes", "rest": "No rest",
                    "timer": 1200, "muscle": "Full Body · Spine · Hips",
                    "difficulty": "Easy", "calories": "~60 kcal total",
                    "youtube_id": "v7AYKMP6rOE",
                    "how_to": [
                        "Begin in Child's Pose — knees wide, arms extended forward, forehead to the mat. Hold 60 seconds.",
                        "Move into Cat-Cow: on all fours, alternate between arching your back (cow) and rounding it (cat). 10 cycles.",
                        "Flow into Downward Dog — hips high, heels pressing toward the floor, arms straight. Hold 30 seconds.",
                        "Step one foot forward into a Low Lunge. Sink your hips and open your chest. Hold 30 seconds each side.",
                        "Finish in Savasana — lie flat, arms slightly out, eyes closed. Focus only on your breath. 2 minutes."
                    ],
                    "common_mistakes": ["Forcing flexibility — never push into pain", "Holding your breath", "Moving too quickly between poses"],
                    "tip": "Focus on breathing and alignment"
                },
                {
                    "name": "Hip Flexor Stretches", "sets": "3 × 30 seconds each side", "rest": "15s between sides",
                    "timer": 30, "muscle": "Psoas · Iliacus · Rectus Femoris",
                    "difficulty": "Easy", "calories": "~2 kcal/set",
                    "youtube_id": "YqF8GBdRplk",
                    "how_to": [
                        "Kneel on your right knee with your left foot forward (low lunge position).",
                        "Shift your hips forward gently until you feel a stretch at the front of your right hip.",
                        "Keep your torso tall and avoid leaning forward — the stretch should be felt in the hip, not the lower back.",
                        "For a deeper stretch, raise your right arm overhead and lean slightly to the left.",
                        "Hold for 30 seconds, breathing deeply. Switch sides."
                    ],
                    "common_mistakes": ["Arching the lower back to compensate", "Front knee collapsing inward", "Pushing too hard too fast"],
                    "tip": "Feel a gentle pull, never pain"
                },
                {
                    "name": "Thoracic Rotations", "sets": "2 × 10 reps each side", "rest": "30s rest",
                    "timer": 30, "muscle": "Thoracic Spine · Obliques · Shoulder Girdle",
                    "difficulty": "Easy", "calories": "~2 kcal/set",
                    "youtube_id": "SDNlGf2GKzY",
                    "how_to": [
                        "Sit cross-legged or kneel. Place your right hand behind your head, elbow out to the side.",
                        "Breathe in. As you exhale, rotate your upper back to the right — leading with your elbow.",
                        "Your hips should stay completely still — only your upper back moves.",
                        "Return to centre on the inhale. That is one rep.",
                        "Complete all reps on the right before switching to the left side."
                    ],
                    "common_mistakes": ["Rotating from the hips (cheating)", "Moving too fast", "Neck twisting instead of thoracic spine"],
                    "tip": "Keep hips still, rotate upper back"
                },
                {
                    "name": "Foam Rolling", "sets": "10 minutes total body", "rest": "Continuous",
                    "timer": 600, "muscle": "Fascia · Calves · Quads · IT Band · Upper Back",
                    "difficulty": "Easy", "calories": "~15 kcal total",
                    "youtube_id": "nt8njmCNuK4",
                    "how_to": [
                        "Start on your calves: place the roller under your lower leg and roll slowly from ankle to knee. 90 seconds.",
                        "Move to your quads: lie face-down, roller under your thighs. Roll from hip to knee. 90 seconds.",
                        "IT Band: roll the outer thigh from hip to just above the knee — go slowly. 90 seconds each side.",
                        "Upper back: sit in front of the roller, lean back with it at your mid-back. Support your head. 2 minutes.",
                        "Pause on any tender spots for 20–30 seconds until tension releases."
                    ],
                    "common_mistakes": ["Rolling too fast", "Skipping tight or painful areas", "Forgetting to breathe through discomfort"],
                    "tip": "Pause 20–30s on tight spots"
                },
                {
                    "name": "Brisk Walk", "sets": "30 minutes", "rest": "N/A",
                    "timer": 1800, "muscle": "Cardiovascular · Legs · Posture Muscles",
                    "difficulty": "Easy", "calories": "~150 kcal total",
                    "youtube_id": "njeZ29umqVE",
                    "how_to": [
                        "Start with a 3-minute easy warm-up walk at a comfortable pace to get circulation going.",
                        "Increase to a brisk pace — you should be able to speak in short sentences but not sing.",
                        "Aim for roughly 100–120 steps per minute. Swing your arms naturally.",
                        "Keep your posture tall — shoulders back, gaze forward, core lightly engaged.",
                        "In the final 3 minutes, gradually slow down to a cool-down stroll."
                    ],
                    "common_mistakes": ["Staring at phone (poor posture)", "Shuffling instead of heel-to-toe stride", "Skipping the warm-up and cool-down"],
                    "tip": "Aim for 100+ steps per minute"
                },
            ]
        },
        3: {
            "theme": "🏃 Cardio & Core", "color": "#ff6600",
            "exercises": [
                {
                    "name": "Jump Rope / High Knees", "sets": "5 rounds × 1 minute", "rest": "30s rest",
                    "timer": 60, "muscle": "Cardiovascular · Calves · Hip Flexors",
                    "difficulty": "Intermediate", "calories": "~12 kcal/round",
                    "youtube_id": "u3zgHI8QnqE",
                    "how_to": [
                        "If using a jump rope: hold handles at hip level, turn rope with your wrists (not your whole arms).",
                        "Stay on the balls of your feet and jump just high enough for the rope to pass underneath.",
                        "If doing high knees: drive each knee up to hip height alternately as fast as you can control.",
                        "Keep your core braced and your arms pumping. Land softly — never flat-footed.",
                        "Maintain rhythm for the full 60 seconds. Rest 30 seconds between rounds."
                    ],
                    "common_mistakes": ["Landing heavily on heels", "Using arms instead of wrists for rope", "Letting knees drop below hip height on high knees"],
                    "tip": "Stay light on your feet"
                },
                {
                    "name": "Burpees", "sets": "4 sets × 10 reps", "rest": "60s rest",
                    "timer": 60, "muscle": "Full Body · Cardiovascular · Core",
                    "difficulty": "Hard", "calories": "~10 kcal/set",
                    "youtube_id": "dZgVxmf6jkA",
                    "how_to": [
                        "Stand with feet shoulder-width. Jump up with arms overhead, then land softly with knees slightly bent.",
                        "Immediately place your hands on the floor and jump both feet back into a high plank.",
                        "Perform one push-up (chest to floor).",
                        "Jump your feet back to your hands in one explosive movement.",
                        "Explode upward into the jump, reaching arms overhead. That completes one rep."
                    ],
                    "common_mistakes": ["Skipping the push-up (reduces intensity)", "Sagging hips in the plank", "Not fully extending the jump"],
                    "tip": "Explosive jump, soft landing"
                },
                {
                    "name": "Mountain Climbers", "sets": "3 sets × 30 seconds", "rest": "30s rest",
                    "timer": 30, "muscle": "Core · Hip Flexors · Cardiovascular",
                    "difficulty": "Intermediate", "calories": "~5 kcal/set",
                    "youtube_id": "nmwgirgXLYM",
                    "how_to": [
                        "Start in a high plank position — hands under shoulders, body in a straight line.",
                        "Drive your right knee toward your chest as far as possible.",
                        "Quickly switch — drive the left knee forward as the right leg extends back.",
                        "Alternate rapidly for 30 seconds. The faster you go, the more cardiovascular benefit.",
                        "Keep your hips level throughout — do not let them pike up or sag down."
                    ],
                    "common_mistakes": ["Piking hips (too easy on core)", "Looking up (neck strain)", "Slow foot switches (loses cardio benefit)"],
                    "tip": "Keep hips low and level"
                },
                {
                    "name": "Russian Twists", "sets": "3 sets × 20 reps", "rest": "45s rest",
                    "timer": 45, "muscle": "Obliques · Rectus Abdominis · Hip Flexors",
                    "difficulty": "Intermediate", "calories": "~5 kcal/set",
                    "youtube_id": "wkD8rjkodUI",
                    "how_to": [
                        "Sit on the floor with knees bent at 90°. Lean back until your torso is at about 45°.",
                        "Lift your feet off the floor (or keep them down for a beginner modification).",
                        "Clasp your hands together or hold a weight. Rotate your torso fully to the right.",
                        "Return through centre and rotate fully to the left. That is one rep.",
                        "Move in a controlled manner — do not use momentum to swing the weight."
                    ],
                    "common_mistakes": ["Only moving arms, not torso", "Moving too fast — loss of control", "Holding breath"],
                    "tip": "Feet elevated for more challenge"
                },
                {
                    "name": "Bicycle Crunches", "sets": "3 sets × 20 reps", "rest": "45s rest",
                    "timer": 45, "muscle": "Obliques · Rectus Abdominis",
                    "difficulty": "Intermediate", "calories": "~5 kcal/set",
                    "youtube_id": "1we3bh9nhqM",
                    "how_to": [
                        "Lie on your back, hands lightly behind your head (do not pull your neck). Lift both feet off the floor.",
                        "Bring your right knee toward your chest as your left leg extends.",
                        "Rotate your left elbow toward your right knee — your shoulder, not just elbow, should move.",
                        "Switch smoothly — left knee in, right leg out, right elbow toward left knee.",
                        "Keep the movement slow and deliberate. The rotation must come from your core."
                    ],
                    "common_mistakes": ["Pulling the neck instead of rotating the shoulder", "Moving too fast (loses core activation)", "Not fully extending the straight leg"],
                    "tip": "Slow and controlled, full rotation"
                },
                {
                    "name": "Dead Bug", "sets": "3 sets × 10 reps each side", "rest": "45s rest",
                    "timer": 45, "muscle": "Deep Core · Transverse Abdominis · Hip Flexors",
                    "difficulty": "Intermediate", "calories": "~4 kcal/set",
                    "youtube_id": "g_BYB0R-4Ws",
                    "how_to": [
                        "Lie on your back with arms pointing straight up to the ceiling. Lift knees to 90° (tabletop position).",
                        "Press your lower back firmly into the floor — it must stay in contact throughout the whole set.",
                        "Slowly lower your right arm overhead AND your left leg toward the floor simultaneously.",
                        "Return to start before switching to left arm and right leg. That is one rep per side.",
                        "If your lower back lifts off the floor at any point, reduce the range of motion."
                    ],
                    "common_mistakes": ["Lower back arching off floor", "Moving too fast", "Holding breath — exhale as you lower"],
                    "tip": "Lower back pressed to floor the whole time"
                },
            ]
        },
        4: {
            "theme": "🏋️ Full Body Compound", "color": "#ff3366",
            "exercises": [
                {
                    "name": "Deadlifts", "sets": "4 sets × 8 reps", "rest": "2 min rest",
                    "timer": 120, "muscle": "Posterior Chain · Glutes · Back · Hamstrings",
                    "difficulty": "Hard", "calories": "~14 kcal/set",
                    "youtube_id": "op9kVnSso6Q",
                    "how_to": [
                        "Stand with feet hip-width, bar over mid-foot. Grip the bar just outside your shins with an overhand grip.",
                        "Hinge down to grip: hips above knees, chest up, neutral spine. Pull the slack out of the bar.",
                        "Take a deep breath, brace hard, then push the floor away with your legs.",
                        "The bar should drag up your shins and thighs — keep it as close to your body as possible.",
                        "Lock out by driving your hips forward and squeezing your glutes. Lower with control."
                    ],
                    "common_mistakes": ["Bar drifting forward", "Jerking the bar off the floor", "Rounding the lower back"],
                    "tip": "Bar close to shins, neutral spine"
                },
                {
                    "name": "Pull-Ups / Lat Pulldown", "sets": "4 sets × 8 reps", "rest": "90s rest",
                    "timer": 90, "muscle": "Latissimus Dorsi · Biceps · Rear Delts",
                    "difficulty": "Hard", "calories": "~9 kcal/set",
                    "youtube_id": "eGo4IYlbE5g",
                    "how_to": [
                        "Grip the bar slightly wider than shoulder-width with an overhand grip.",
                        "Hang with arms fully extended — this is the bottom of every rep. Do not skip this.",
                        "Initiate the pull by depressing your shoulder blades (pull them down and together).",
                        "Drive your elbows toward your hips to bring your chin above the bar.",
                        "Lower under full control over 3 seconds. Do not drop or swing."
                    ],
                    "common_mistakes": ["Not reaching full hang at bottom", "Kipping / using momentum", "Pulling with arms only — not lats"],
                    "tip": "Lead with elbows, full hang at bottom"
                },
                {
                    "name": "Dumbbell Bench Press", "sets": "3 sets × 10 reps", "rest": "75s rest",
                    "timer": 75, "muscle": "Pectorals · Anterior Deltoid · Triceps",
                    "difficulty": "Intermediate", "calories": "~9 kcal/set",
                    "youtube_id": "VmB1G1K7v94",
                    "how_to": [
                        "Lie on a flat bench, feet flat on the floor. Hold dumbbells at chest level, palms facing forward.",
                        "Create a slight arch in your lower back — your shoulder blades should be retracted and depressed.",
                        "Press the dumbbells upward and slightly inward until your arms are almost fully extended.",
                        "Lower slowly over 3 seconds, bringing the dumbbells to chest height with elbows at ~75° from your body.",
                        "Do not let the weights drift too wide — keep control on the way down."
                    ],
                    "common_mistakes": ["Elbows flared 90° out (shoulder impingement)", "Bouncing dumbbells off chest", "Feet raised off the floor"],
                    "tip": "Slight arch, feet flat on floor"
                },
                {
                    "name": "Goblet Squat", "sets": "3 sets × 12 reps", "rest": "60s rest",
                    "timer": 60, "muscle": "Quads · Glutes · Core · Upper Back",
                    "difficulty": "Beginner", "calories": "~8 kcal/set",
                    "youtube_id": "MeIiIdhvXT4",
                    "how_to": [
                        "Hold a single dumbbell or kettlebell vertically at chest height with both hands cupping the top.",
                        "Stand with feet slightly wider than shoulder-width, toes turned out 15–30°.",
                        "Squat down, driving your elbows between your knees at the bottom — this cue forces an upright torso.",
                        "Go as deep as your mobility allows, ideally until your hips are below parallel.",
                        "Drive through your heels to stand, keeping the weight tight to your chest throughout."
                    ],
                    "common_mistakes": ["Torso collapsing forward", "Heels rising off the floor", "Knees caving in"],
                    "tip": "Elbows between knees at bottom"
                },
                {
                    "name": "Arnold Press", "sets": "3 sets × 10 reps", "rest": "60s rest",
                    "timer": 60, "muscle": "All 3 Deltoid Heads · Triceps · Rotator Cuff",
                    "difficulty": "Intermediate", "calories": "~7 kcal/set",
                    "youtube_id": "6Z15_WdXmVw",
                    "how_to": [
                        "Sit or stand holding dumbbells at shoulder height with palms facing you (like the top of a curl).",
                        "As you press the dumbbells upward, rotate your hands outward so palms face forward at the top.",
                        "Press until arms are fully extended (soft elbows).",
                        "Reverse the rotation as you lower back down — palms end facing you again at the bottom.",
                        "This rotation recruits all three heads of the deltoid in one fluid movement."
                    ],
                    "common_mistakes": ["Not completing the full rotation", "Using too much weight (sacrifices range of motion)", "Arching the lower back"],
                    "tip": "Rotate palms as you press"
                },
                {
                    "name": "Farmer's Walk", "sets": "3 rounds × 30 meters", "rest": "60s rest",
                    "timer": 60, "muscle": "Forearms · Traps · Core · Legs",
                    "difficulty": "Intermediate", "calories": "~8 kcal/round",
                    "youtube_id": "rt0PmP9kO2w",
                    "how_to": [
                        "Pick up two heavy dumbbells or kettlebells, one in each hand. Stand tall.",
                        "Retract and depress your shoulder blades — think 'proud chest'.",
                        "Walk with purpose in a straight line, taking short, controlled steps.",
                        "Keep your core braced as if doing a standing plank. Do not lean to either side.",
                        "Set the weights down with control. Shake out your grip before the next set."
                    ],
                    "common_mistakes": ["Hunching shoulders", "Leaning to one side", "Steps too long — lose stability"],
                    "tip": "Tall posture, grip tight"
                },
            ]
        },
        5: {
            "theme": "⚡ HIIT & Agility", "color": "#ffcc00",
            "exercises": [
                {
                    "name": "Sprint Intervals", "sets": "8 × 30-second sprints", "rest": "90s walk recovery",
                    "timer": 30, "muscle": "Cardiovascular · Full Body",
                    "difficulty": "Hard", "calories": "~15 kcal/sprint",
                    "youtube_id": "Sf7N82k8xKQ",
                    "how_to": [
                        "Warm up with a 5-minute jog before beginning. Mark out a straight 40–60m course.",
                        "At the start signal, explode off the line — drive your knees high and pump your arms hard.",
                        "Sprint at 95–100% effort for the full 30 seconds.",
                        "Walk slowly for 90 seconds to recover — do not sit or stop completely.",
                        "Repeat for all 8 intervals. Your speed will drop by round 5–6 — that is normal and the point."
                    ],
                    "common_mistakes": ["Not going all-out (defeats the purpose)", "Cutting the rest short", "Skipping the warm-up"],
                    "tip": "All-out effort, then true recovery"
                },
                {
                    "name": "Box Jumps", "sets": "4 sets × 8 reps", "rest": "60s rest",
                    "timer": 60, "muscle": "Quads · Glutes · Calves · CNS Power",
                    "difficulty": "Hard", "calories": "~8 kcal/set",
                    "youtube_id": "52r_Ul5k03g",
                    "how_to": [
                        "Stand 30 cm from a sturdy box. Feet shoulder-width, slight crouch with arms back.",
                        "Swing your arms forward and jump — use your entire body to generate power.",
                        "Land with both feet simultaneously in the center of the box, knees bent to absorb impact.",
                        "Stand fully upright on the box, then step (do NOT jump) back down one foot at a time.",
                        "Reset your stance fully before the next jump — quality over speed."
                    ],
                    "common_mistakes": ["Jumping back down (Achilles injury risk)", "Incomplete hip extension on landing", "Box too high (technique breaks down)"],
                    "tip": "Land softly with knees bent"
                },
                {
                    "name": "Lateral Shuffles", "sets": "4 × 20 meters", "rest": "45s rest",
                    "timer": 45, "muscle": "Hip Abductors · Quads · Cardiovascular",
                    "difficulty": "Intermediate", "calories": "~6 kcal/set",
                    "youtube_id": "lf3VgGFmFaU",
                    "how_to": [
                        "Start in an athletic stance: knees bent, hips low, weight on the balls of your feet.",
                        "Push off your right foot to shuffle laterally to the left — lead foot first, trailing foot follows.",
                        "Feet should never cross — maintain the athletic stance width throughout.",
                        "Stay low the entire time. Touching the floor at each end is a good way to ensure depth.",
                        "Shuffle 20 meters in one direction, then immediately shuffle back."
                    ],
                    "common_mistakes": ["Standing up tall (loses agility benefit)", "Feet crossing (trip hazard)", "Reaching with trailing foot too slowly"],
                    "tip": "Stay low, quick feet"
                },
                {
                    "name": "Medicine Ball Slams", "sets": "3 sets × 12 reps", "rest": "60s rest",
                    "timer": 60, "muscle": "Core · Lats · Shoulders · Full Body Power",
                    "difficulty": "Hard", "calories": "~10 kcal/set",
                    "youtube_id": "1R_L5n5L2hg",
                    "how_to": [
                        "Stand with feet shoulder-width, holding a medicine ball at hip level.",
                        "Raise the ball overhead — fully extend your body, rise onto your toes.",
                        "Slam the ball into the floor as hard as possible, bending at the hips and knees.",
                        "Catch the bounce (or pick it up) before it rolls away.",
                        "Each slam should use your entire body — not just your arms."
                    ],
                    "common_mistakes": ["Using only arms, not full body", "Slamming with a rounded back", "Not fully extending overhead"],
                    "tip": "Full body extension overhead"
                },
                {
                    "name": "Jump Squats", "sets": "3 sets × 15 reps", "rest": "60s rest",
                    "timer": 60, "muscle": "Quads · Glutes · Calves · Cardiovascular",
                    "difficulty": "Hard", "calories": "~10 kcal/set",
                    "youtube_id": "A-cFYWvaHr0",
                    "how_to": [
                        "Stand with feet shoulder-width. Perform a regular squat — hips below parallel.",
                        "At the bottom of the squat, explode upward as powerfully as possible.",
                        "Extend your hips, knees, and ankles fully in the air (triple extension).",
                        "Land softly with both feet simultaneously, absorbing the impact through bent knees.",
                        "Go immediately into the next squat on landing — minimize ground contact time."
                    ],
                    "common_mistakes": ["Not squatting deep before jumping", "Landing with straight legs (knee injury risk)", "Looking down on landing"],
                    "tip": "Squat deep, explode upward"
                },
                {
                    "name": "Cool-Down Stretch", "sets": "10 minutes", "rest": "N/A",
                    "timer": 600, "muscle": "Full Body · Parasympathetic Recovery",
                    "difficulty": "Easy", "calories": "~15 kcal total",
                    "youtube_id": "sTxC3J3gQEU",
                    "how_to": [
                        "Quad stretch: stand on one leg, pull your opposite ankle toward your glutes. 30 seconds each.",
                        "Hamstring stretch: stand, hinge forward at the hips with soft knees until you feel a pull. 45 seconds.",
                        "Hip flexor lunge stretch: low lunge, sink hips forward. 30 seconds each side.",
                        "Chest opener: interlace fingers behind your back, squeeze shoulder blades, open your chest upward. 30 seconds.",
                        "Finish lying on your back in a full-body extension — breathe slowly and let your heart rate fall. 2 minutes."
                    ],
                    "common_mistakes": ["Skipping this — recovery is as important as training", "Bouncing instead of static holds", "Rushing through it"],
                    "tip": "Hold each stretch 20–30 seconds"
                },
            ]
        },
        6: {
            "theme": "😌 Rest & Restore", "color": "#00ccff",
            "exercises": [
                {
                    "name": "Gentle Walk", "sets": "20–30 minutes", "rest": "N/A",
                    "timer": 1200, "muscle": "Cardiovascular (Light) · Mind",
                    "difficulty": "Easy", "calories": "~80–120 kcal",
                    "youtube_id": "njeZ29umqVE",
                    "how_to": [
                        "Leave your phone on Do Not Disturb or at home if possible.",
                        "Walk at a comfortable, easy pace — slow enough to hold a full conversation effortlessly.",
                        "Focus on your surroundings: notice the air, sounds, and sights around you.",
                        "Swing your arms naturally and take full, deep breaths through your nose.",
                        "There is no destination or target. The only goal is movement and mental reset."
                    ],
                    "common_mistakes": ["Turning it into a power walk (misses the recovery purpose)", "Staring at phone the whole time", "Setting a pace goal"],
                    "tip": "Easy pace, enjoy the outdoors"
                },
                {
                    "name": "Full Body Stretching", "sets": "15 minutes", "rest": "Continuous",
                    "timer": 900, "muscle": "Full Body · Flexibility · Tension Release",
                    "difficulty": "Easy", "calories": "~20 kcal",
                    "youtube_id": "qULTwquOuT4",
                    "how_to": [
                        "Neck rolls: gently drop your ear to shoulder, hold 20s, roll forward and to the other side.",
                        "Doorway chest stretch: arms at 90°, lean through a doorframe. 45 seconds.",
                        "Seated forward fold: legs extended, reach for your feet. Hold 60 seconds, breathe into the stretch.",
                        "Figure-4 glute stretch: lie on your back, ankle over opposite knee, pull toward chest. 45 seconds each.",
                        "Child's pose: kneel, sit back on heels, arms forward. Breathe deeply for 2 minutes."
                    ],
                    "common_mistakes": ["Stretching cold muscles (always warm up first)", "Holding breath", "Comparing your range to others"],
                    "tip": "Focus on areas that feel tight"
                },
                {
                    "name": "Breathwork / Meditation", "sets": "10 minutes", "rest": "N/A",
                    "timer": 600, "muscle": "Nervous System · Stress Response",
                    "difficulty": "Easy", "calories": "~5 kcal",
                    "youtube_id": "tybOi4hjZFQ",
                    "how_to": [
                        "Sit comfortably or lie down. Close your eyes and relax your jaw and shoulders.",
                        "Begin Box Breathing: inhale slowly for 4 counts.",
                        "Hold your breath for 4 counts.",
                        "Exhale slowly for 4 counts.",
                        "Hold empty for 4 counts. Repeat this cycle for 10 minutes. If your mind wanders, gently return to the count."
                    ],
                    "common_mistakes": ["Forcing the breath (should feel natural)", "Giving up after 2 minutes when it feels awkward", "Expecting immediate results — consistency matters"],
                    "tip": "Box breathing: 4 in, 4 hold, 4 out, 4 hold"
                },
                {
                    "name": "Light Foam Rolling", "sets": "10 minutes", "rest": "Continuous",
                    "timer": 600, "muscle": "Calves · Quads · Upper Back · Glutes",
                    "difficulty": "Easy", "calories": "~12 kcal",
                    "youtube_id": "nt8njmCNuK4",
                    "how_to": [
                        "Calves: sit on the floor, roller under your calves. Lift your hips and roll slowly. 2 minutes.",
                        "Glutes: sit on the roller, cross one ankle over your opposite knee. Roll slowly. 90 seconds each side.",
                        "Upper back: roller perpendicular to your spine at mid-back. Support head, open chest. 2 minutes.",
                        "Quads: face down, roller under thighs. 2 minutes total, front and sides.",
                        "Today is not for pressure — use light, gentle rolling to promote circulation and calm."
                    ],
                    "common_mistakes": ["Rolling your lower back directly (harmful)", "Too much pressure on Sunday — you're restoring", "Holding your breath"],
                    "tip": "Calves, quads, upper back"
                },
            ]
        },
    }

    today = datetime.now().weekday()
    day_names = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

    # ── SESSION STATE INIT ─────────────────────────────────────────────────
    if 'workout_mode' not in st.session_state:
        st.session_state.workout_mode = False
    if 'workout_ex_idx' not in st.session_state:
        st.session_state.workout_ex_idx = 0
    if 'workout_timer_running' not in st.session_state:
        st.session_state.workout_timer_running = False
    if 'workout_timer_remaining' not in st.session_state:
        st.session_state.workout_timer_remaining = 0
    if 'workout_day' not in st.session_state:
        st.session_state.workout_day = today
    if 'workout_phase' not in st.session_state:
        st.session_state.workout_phase = "exercise"  # or "rest"
    if 'workout_history' not in st.session_state:
        st.session_state.workout_history = []
    if 'workout_session_calories' not in st.session_state:
        st.session_state.workout_session_calories = 0
    if 'workout_start_time' not in st.session_state:
        st.session_state.workout_start_time = None
    if 'custom_workouts' not in st.session_state:
        st.session_state.custom_workouts = {}

    # ── WORKOUT MODE — FULL SCREEN ACTIVE WORKOUT ─────────────────────────
    if st.session_state.workout_mode:
        # Handle custom workout (day=999) by loading from custom_workouts
        day_idx = st.session_state.workout_day
        if day_idx == 999:
            cw_name = st.session_state.get('current_custom_workout', '')
            cw_data = st.session_state.custom_workouts.get(cw_name, {})
            if not cw_data:
                st.error("Custom workout not found.")
                st.session_state.workout_mode = False
                st.rerun()
                return
            plan = cw_data
            day_idx_display = 0  # for day_names lookup fallback
        else:
            plan = WEEKLY_PLAN[day_idx]
            day_idx_display = day_idx

        exercises = plan["exercises"]
        ex_idx = st.session_state.workout_ex_idx
        color = plan["color"]

        # Completed check
        if ex_idx >= len(exercises):
            # Calculate total calories and duration
            total_cals = sum(
                int(e['calories'].replace('~','').replace(' kcal/set','').replace(' kcal/round','')
                    .replace(' kcal total','').replace(' kcal','').split('–')[0].strip())
                for e in exercises
            )
            duration_mins = 0
            if st.session_state.workout_start_time:
                duration_mins = int((datetime.now() - st.session_state.workout_start_time).total_seconds() / 60)

            # Save to history (only once per completion)
            if st.session_state.get('workout_just_completed') != st.session_state.get('workout_session_id'):
                day_display_name = day_names[day_idx] if day_idx < 7 else st.session_state.get('current_custom_workout', 'Custom')
                session_record = {
                    "date": datetime.now().strftime("%Y-%m-%d"),
                    "time": datetime.now().strftime("%H:%M"),
                    "day_name": day_display_name,
                    "theme": plan["theme"],
                    "color": color,
                    "exercises_count": len(exercises),
                    "total_calories": total_cals,
                    "duration_mins": duration_mins,
                    "exercises": [e["name"] for e in exercises],
                    "is_custom": day_idx >= 100,
                }
                st.session_state.workout_history.insert(0, session_record)
                st.session_state.workout_just_completed = st.session_state.get('workout_session_id', 0)

            st.markdown(f"""
            <div style="text-align:center; padding:40px 20px 20px;">
                <div style="font-size:5rem; margin-bottom:16px;">🎉</div>
                <div style="font-size:2.5rem; font-weight:900; color:white; margin-bottom:8px;">Workout Complete!</div>
                <div style="font-size:1.1rem; color:#888; margin-bottom:24px;">You crushed {len(exercises)} exercises. Incredible work!</div>
            </div>
            """, unsafe_allow_html=True)

            # Stats row
            s1, s2, s3 = st.columns(3)
            with s1:
                st.markdown(f"""
                <div style="background:rgba(255,165,0,0.1); border:1px solid rgba(255,165,0,0.3);
                            border-radius:16px; padding:20px; text-align:center;">
                    <div style="font-size:2rem;">🔥</div>
                    <div style="font-size:1.8rem; font-weight:900; color:#ffaa00;">{total_cals}</div>
                    <div style="font-size:0.8rem; color:#888;">Calories Burned</div>
                </div>""", unsafe_allow_html=True)
            with s2:
                st.markdown(f"""
                <div style="background:rgba(51,102,255,0.1); border:1px solid rgba(51,102,255,0.3);
                            border-radius:16px; padding:20px; text-align:center;">
                    <div style="font-size:2rem;">⏱</div>
                    <div style="font-size:1.8rem; font-weight:900; color:{color};">{duration_mins}</div>
                    <div style="font-size:0.8rem; color:#888;">Minutes</div>
                </div>""", unsafe_allow_html=True)
            with s3:
                st.markdown(f"""
                <div style="background:rgba(0,204,102,0.1); border:1px solid rgba(0,204,102,0.3);
                            border-radius:16px; padding:20px; text-align:center;">
                    <div style="font-size:2rem;">💪</div>
                    <div style="font-size:1.8rem; font-weight:900; color:#00cc66;">{len(exercises)}</div>
                    <div style="font-size:0.8rem; color:#888;">Exercises Done</div>
                </div>""", unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)
            col_back, col_hist = st.columns(2)
            with col_back:
                if st.button("🏠 Back to Exercise Plan", use_container_width=True):
                    st.session_state.workout_mode = False
                    st.session_state.workout_ex_idx = 0
                    st.session_state.workout_timer_running = False
                    st.session_state.workout_phase = "exercise"
                    st.rerun()
            with col_hist:
                if st.button("📊 View Workout History", use_container_width=True, type="primary"):
                    st.session_state.workout_mode = False
                    st.session_state.workout_ex_idx = 0
                    st.session_state.workout_timer_running = False
                    st.session_state.workout_phase = "exercise"
                    st.session_state.active_tab = "Workout Hub"
                    st.rerun()
            return

        ex = exercises[ex_idx]
        phase = st.session_state.workout_phase

        # ── TOP BAR ───────────────────────────────────────────────────────
        top_left, top_right = st.columns([3, 1])
        with top_left:
            st.markdown(f"""
            <div style="display:flex; align-items:center; gap:12px; margin-bottom:4px;">
                <div style="font-size:0.8rem; color:#888; text-transform:uppercase; letter-spacing:1px;">
                    Exercise {ex_idx + 1} of {len(exercises)}
                </div>
                <div style="flex:1; background:rgba(255,255,255,0.07); border-radius:20px; height:6px; overflow:hidden;">
                    <div style="width:{int(((ex_idx) / len(exercises)) * 100)}%; height:100%;
                                background:linear-gradient(90deg,{color},{color}99); border-radius:20px;
                                transition:width 0.5s ease;"></div>
                </div>
                <div style="font-size:0.8rem; color:{color}; font-weight:700;">{int(((ex_idx) / len(exercises)) * 100)}%</div>
            </div>
            """, unsafe_allow_html=True)
        with top_right:
            if st.button("✕ Exit Workout", use_container_width=True):
                st.session_state.workout_mode = False
                st.session_state.workout_ex_idx = 0
                st.session_state.workout_timer_running = False
                st.session_state.workout_phase = "exercise"
                st.rerun()

        st.markdown("<br>", unsafe_allow_html=True)

        # ── REST PHASE ────────────────────────────────────────────────────
        if phase == "rest":
            rest_time = ex["timer"]
            remaining = st.session_state.workout_timer_remaining

            st.markdown(f"""
            <div style="text-align:center; padding:30px 10px;">
                <div style="font-size:1rem; color:#888; text-transform:uppercase; letter-spacing:2px; margin-bottom:8px;">REST TIME</div>
                <div style="font-size:6rem; font-weight:900; color:#00cc66; line-height:1; font-family:monospace;">{remaining}</div>
                <div style="font-size:1rem; color:#555; margin-top:8px;">seconds remaining</div>
                <div style="margin:20px auto; background:rgba(0,204,102,0.1); border:1px solid rgba(0,204,102,0.3);
                            border-radius:12px; padding:14px 20px; max-width:400px; font-size:0.9rem; color:#00cc66;">
                    💡 Up next: <strong>{exercises[ex_idx + 1]['name'] if ex_idx + 1 < len(exercises) else 'Workout Complete!'}</strong>
                </div>
            </div>
            """, unsafe_allow_html=True)

            col_skip, col_next = st.columns(2)
            with col_skip:
                if st.button("⏭ Skip Rest", use_container_width=True):
                    st.session_state.workout_timer_running = False
                    st.session_state.workout_phase = "exercise"
                    st.session_state.workout_ex_idx += 1
                    st.session_state.workout_timer_remaining = exercises[min(ex_idx + 1, len(exercises) - 1)]["timer"]
                    st.rerun()

            if st.session_state.workout_timer_running and remaining > 0:
                time.sleep(1)
                st.session_state.workout_timer_remaining -= 1
                if st.session_state.workout_timer_remaining <= 0:
                    st.session_state.workout_timer_running = False
                    st.session_state.workout_phase = "exercise"
                    st.session_state.workout_ex_idx += 1
                    next_idx = min(st.session_state.workout_ex_idx, len(exercises) - 1)
                    st.session_state.workout_timer_remaining = exercises[next_idx]["timer"]
                st.rerun()
            return

        # ── EXERCISE PHASE ────────────────────────────────────────────────
        main_col, info_col = st.columns([1.2, 1])

        with main_col:
            # Exercise title card
            st.markdown(f"""
            <div style="background:linear-gradient(135deg,rgba(30,32,40,0.98),rgba(20,22,30,0.95));
                        border:1px solid {color}44; border-radius:20px; padding:28px; margin-bottom:16px;">
                <div style="font-size:0.75rem; color:{color}; text-transform:uppercase; letter-spacing:2px; margin-bottom:6px;">
                    {ex['muscle']}
                </div>
                <div style="font-size:2rem; font-weight:900; color:white; margin-bottom:8px;">{ex['name']}</div>
                <div style="display:flex; gap:16px; flex-wrap:wrap; margin-bottom:16px;">
                    <span style="background:{color}22; color:{color}; padding:4px 12px; border-radius:20px; font-size:0.8rem; font-weight:600;">{ex['sets']}</span>
                    <span style="background:rgba(255,255,255,0.05); color:#888; padding:4px 12px; border-radius:20px; font-size:0.8rem;">{ex['rest']}</span>
                    <span style="background:rgba(255,255,255,0.05); color:#888; padding:4px 12px; border-radius:20px; font-size:0.8rem;">{ex['difficulty']}</span>
                    <span style="background:rgba(255,165,0,0.1); color:#ffaa00; padding:4px 12px; border-radius:20px; font-size:0.8rem;">{ex['calories']}</span>
                </div>
                <div style="background:rgba(255,255,255,0.03); border-left:3px solid {color}; border-radius:0 8px 8px 0;
                            padding:10px 14px; font-size:0.85rem; color:#aaa;">
                    💡 <em>{ex['tip']}</em>
                </div>
            </div>
            """, unsafe_allow_html=True)

            # ── VIDEO TUTORIAL ────────────────────────────────────────────
            st.markdown(f"""
            <div style="background:rgba(20,22,30,0.9); border:1px solid rgba(255,255,255,0.06);
                        border-radius:16px; padding:18px; margin-bottom:16px;">
                <div style="font-size:0.75rem; color:#888; text-transform:uppercase; letter-spacing:1px; margin-bottom:12px;">
                    🎬 How to do it
                </div>
                <div style="position:relative; width:100%; padding-bottom:56.25%; border-radius:10px; overflow:hidden; background:#000;">
                    <iframe
                        src="https://www.youtube.com/embed/{ex['youtube_id']}?rel=0&modestbranding=1&controls=1"
                        style="position:absolute; top:0; left:0; width:100%; height:100%; border:none; border-radius:10px;"
                        allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture"
                        allowfullscreen>
                    </iframe>
                </div>
            </div>
            """, unsafe_allow_html=True)

            # Collapsible step-by-step cues below the video
            with st.expander("📋 Step-by-step cues", expanded=False):
                for step_i, step in enumerate(ex["how_to"]):
                    st.markdown(f"""
                    <div style="display:flex; gap:12px; padding:8px 0;
                                border-bottom:1px solid rgba(255,255,255,0.04);">
                        <div style="min-width:24px; height:24px; border-radius:50%;
                                    background:{color}22; border:1px solid {color}66;
                                    color:{color}; font-size:0.72rem; font-weight:700;
                                    display:flex; align-items:center; justify-content:center;">
                            {step_i + 1}
                        </div>
                        <div style="color:#ccc; font-size:0.88rem; line-height:1.5;">{step}</div>
                    </div>
                    """, unsafe_allow_html=True)

            # Common mistakes
            st.markdown(f"""
            <div style="background:rgba(255,50,50,0.05); border:1px solid rgba(255,50,50,0.15);
                        border-radius:14px; padding:16px; margin-bottom:16px;">
                <div style="font-size:0.75rem; color:#ff6666; text-transform:uppercase; letter-spacing:1px; margin-bottom:10px;">
                    ⚠️ Common Mistakes to Avoid
                </div>
            """, unsafe_allow_html=True)
            for mistake in ex["common_mistakes"]:
                st.markdown(f"""
                <div style="display:flex; align-items:center; gap:8px; padding:4px 0;">
                    <div style="color:#ff4444; font-size:0.75rem;">✕</div>
                    <div style="color:#bb6666; font-size:0.83rem;">{mistake}</div>
                </div>
                """, unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)

        with info_col:
            # ── TIMER SECTION ─────────────────────────────────────────────
            remaining = st.session_state.workout_timer_remaining
            total = ex["timer"]
            pct = (remaining / total) * 100 if total > 0 else 0

            mins = remaining // 60
            secs = remaining % 60
            time_str = f"{mins}:{secs:02d}" if mins > 0 else f"{secs}s"

            # Choose color based on urgency
            if pct > 50:
                t_color = color
            elif pct > 20:
                t_color = "#ffcc00"
            else:
                t_color = "#ff4444"

            st.markdown(f"""
            <div style="background:rgba(20,22,30,0.95); border:1px solid {t_color}44;
                        border-radius:20px; padding:28px; text-align:center; margin-bottom:16px;">
                <div style="font-size:0.75rem; color:#888; text-transform:uppercase; letter-spacing:1px; margin-bottom:12px;">
                    ⏱ Rest Timer
                </div>
                <div style="position:relative; width:140px; height:140px; margin:0 auto 16px;">
                    <svg width="140" height="140" style="transform:rotate(-90deg);">
                        <circle cx="70" cy="70" r="60" fill="none" stroke="rgba(255,255,255,0.05)" stroke-width="8"/>
                        <circle cx="70" cy="70" r="60" fill="none" stroke="{t_color}" stroke-width="8"
                            stroke-dasharray="{2 * 3.14159 * 60}"
                            stroke-dashoffset="{2 * 3.14159 * 60 * (1 - pct/100)}"
                            stroke-linecap="round"/>
                    </svg>
                    <div style="position:absolute; top:50%; left:50%; transform:translate(-50%,-50%);
                                font-size:2rem; font-weight:900; color:white; font-family:monospace;">
                        {time_str}
                    </div>
                </div>
                <div style="font-size:0.8rem; color:#555;">Duration for this exercise</div>
            </div>
            """, unsafe_allow_html=True)

            # Timer controls
            if not st.session_state.workout_timer_running:
                if st.button("▶ Start Timer", use_container_width=True, type="primary"):
                    st.session_state.workout_timer_running = True
                    st.rerun()
            else:
                if st.button("⏸ Pause", use_container_width=True):
                    st.session_state.workout_timer_running = False
                    st.rerun()

            if st.button("🔄 Reset Timer", use_container_width=True):
                st.session_state.workout_timer_remaining = ex["timer"]
                st.session_state.workout_timer_running = False
                st.rerun()

            st.markdown("<br>", unsafe_allow_html=True)

            # Nav buttons
            col_prev, col_next = st.columns(2)
            with col_prev:
                if ex_idx > 0:
                    if st.button("← Prev", use_container_width=True):
                        st.session_state.workout_ex_idx -= 1
                        st.session_state.workout_timer_running = False
                        st.session_state.workout_phase = "exercise"
                        st.session_state.workout_timer_remaining = exercises[ex_idx - 1]["timer"]
                        st.rerun()
            with col_next:
                next_label = "Done ✓" if ex_idx == len(exercises) - 1 else "Next →"
                if st.button(next_label, use_container_width=True, type="primary"):
                    st.session_state.workout_timer_running = False
                    # ── AUTO-LOG calories for completed exercise ───────────
                    if 'calorie_log' not in st.session_state:
                        st.session_state.calorie_log = []
                    try:
                        cal_val = int(ex['calories'].replace('~','').replace(' kcal/set','')
                                      .replace(' kcal/round','').replace(' kcal total','')
                                      .replace(' kcal','').split('–')[0].strip())
                    except Exception:
                        cal_val = 0
                    if cal_val > 0:
                        st.session_state.calorie_log.insert(0, {
                            "time": datetime.now().strftime("%H:%M"),
                            "date": datetime.now().strftime("%Y-%m-%d"),
                            "name": ex["name"],
                            "sets": ex["sets"],
                            "calories": cal_val,
                            "note": f"Auto-logged • {plan['theme']}",
                        })
                    # ──────────────────────────────────────────────────────
                    if ex_idx < len(exercises) - 1:
                        st.session_state.workout_phase = "rest"
                        st.session_state.workout_timer_remaining = ex["timer"]
                        st.session_state.workout_timer_running = True
                    else:
                        st.session_state.workout_ex_idx = len(exercises)
                    st.rerun()

            # Mini exercise list
            st.markdown(f"""
            <div style="background:rgba(20,22,30,0.9); border:1px solid rgba(255,255,255,0.06);
                        border-radius:14px; padding:16px; margin-top:16px;">
                <div style="font-size:0.72rem; color:#888; text-transform:uppercase; letter-spacing:1px; margin-bottom:10px;">
                    Workout Progress
                </div>
            """, unsafe_allow_html=True)
            for i, e in enumerate(exercises):
                if i < ex_idx:
                    dot_color, dot_bg, text_color = "#00cc66", "rgba(0,204,102,0.15)", "#00cc66"
                    icon = "✓"
                elif i == ex_idx:
                    dot_color, dot_bg, text_color = color, f"{color}22", "white"
                    icon = "▶"
                else:
                    dot_color, dot_bg, text_color = "#333", "rgba(255,255,255,0.03)", "#555"
                    icon = str(i + 1)
                st.markdown(f"""
                <div style="display:flex; align-items:center; gap:10px; padding:5px 0;
                            border-bottom:1px solid rgba(255,255,255,0.03);">
                    <div style="min-width:22px; height:22px; border-radius:50%;
                                background:{dot_bg}; border:1px solid {dot_color}66;
                                color:{dot_color}; font-size:0.65rem; font-weight:700;
                                display:flex; align-items:center; justify-content:center;">{icon}</div>
                    <div style="font-size:0.78rem; color:{text_color}; font-weight:{'600' if i == ex_idx else '400'};">{e['name']}</div>
                </div>
                """, unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)

        # Auto-tick the timer
        if st.session_state.workout_timer_running and remaining > 0:
            time.sleep(1)
            st.session_state.workout_timer_remaining -= 1
            if st.session_state.workout_timer_remaining <= 0:
                st.session_state.workout_timer_running = False
            st.rerun()

        return  # Don't render the plan view when in workout mode

    # ── PLAN VIEW (not in workout mode) ───────────────────────────────────
    view_mode = st.radio("📅 View Mode:", ["Today's Plan", "Full Week Schedule"], horizontal=True)
    st.markdown("<br>", unsafe_allow_html=True)

    if view_mode == "Today's Plan":
        today_plan = WEEKLY_PLAN[today]
        day_name = day_names[today]

        # Today's header
        st.markdown(f"""
        <div style="background:linear-gradient(135deg,rgba(51,102,255,0.15),rgba(0,210,255,0.1));
                    border:1px solid {today_plan['color']}44; border-radius:20px; padding:25px;
                    margin-bottom:20px; text-align:center;">
            <div style="font-size:0.85rem; color:#888; text-transform:uppercase; letter-spacing:2px;">Today — {day_name}</div>
            <div style="font-size:2rem; font-weight:bold; margin:8px 0; color:white;">{today_plan['theme']}</div>
            <div style="font-size:0.9rem; color:{today_plan['color']};">{len(today_plan['exercises'])} exercises · Ready to go?</div>
        </div>
        """, unsafe_allow_html=True)

        # Big START button
        col_l, col_start, col_r = st.columns([1, 2, 1])
        with col_start:
            if st.button(f"🚀 Start Today's Workout", use_container_width=True, type="primary"):
                st.session_state.workout_mode = True
                st.session_state.workout_ex_idx = 0
                st.session_state.workout_day = today
                st.session_state.workout_phase = "exercise"
                st.session_state.workout_timer_running = False
                st.session_state.workout_timer_remaining = today_plan["exercises"][0]["timer"]
                st.session_state.workout_start_time = datetime.now()
                st.session_state.workout_session_id = int(time.time())
                st.rerun()

        st.markdown("<br>", unsafe_allow_html=True)

        # Exercise preview cards with individual Start buttons
        for idx, ex in enumerate(today_plan["exercises"]):
            col_card, col_btn = st.columns([5, 1])
            with col_card:
                st.markdown(f"""
                <div style="background:rgba(30,32,40,0.9); border:1px solid {today_plan['color']}33;
                            border-left:4px solid {today_plan['color']}; border-radius:14px;
                            padding:14px 18px; display:flex; align-items:center; gap:16px;">
                    <div style="min-width:32px; height:32px; border-radius:50%;
                                background:{today_plan['color']}22; color:{today_plan['color']};
                                font-size:0.8rem; font-weight:900; display:flex;
                                align-items:center; justify-content:center;">{idx + 1}</div>
                    <div style="flex:1;">
                        <div style="font-size:1rem; font-weight:bold; color:white;">{ex['name']}</div>
                        <div style="font-size:0.8rem; color:{today_plan['color']}; margin:2px 0;">{ex['sets']} &nbsp;·&nbsp; {ex['muscle']}</div>
                        <div style="font-size:0.75rem; color:#666;">💡 {ex['tip']}</div>
                    </div>
                    <div style="text-align:right;">
                        <div style="font-size:0.75rem; color:#555;">{ex['difficulty']}</div>
                        <div style="font-size:0.75rem; color:#ffaa00;">{ex['calories']}</div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
            with col_btn:
                if st.button(f"▶ Start", key=f"start_ex_{idx}", use_container_width=True):
                    st.session_state.workout_mode = True
                    st.session_state.workout_ex_idx = idx
                    st.session_state.workout_day = today
                    st.session_state.workout_phase = "exercise"
                    st.session_state.workout_timer_running = False
                    st.session_state.workout_timer_remaining = ex["timer"]
                    st.session_state.workout_start_time = datetime.now()
                    st.session_state.workout_session_id = int(time.time())
                    st.rerun()

    else:
        # Full week view
        for day_idx, day_name in enumerate(day_names):
            plan = WEEKLY_PLAN[day_idx]
            is_today = day_idx == today
            with st.expander(f"{plan['theme']} — {day_name}{' 📍' if is_today else ''}", expanded=is_today):
                if is_today:
                    if st.button(f"🚀 Start This Workout", key=f"start_day_{day_idx}", use_container_width=True, type="primary"):
                        st.session_state.workout_mode = True
                        st.session_state.workout_ex_idx = 0
                        st.session_state.workout_day = day_idx
                        st.session_state.workout_phase = "exercise"
                        st.session_state.workout_timer_running = False
                        st.session_state.workout_timer_remaining = plan["exercises"][0]["timer"]
                        st.session_state.workout_start_time = datetime.now()
                        st.session_state.workout_session_id = int(time.time())
                        st.rerun()
                for idx, ex in enumerate(plan["exercises"]):
                    st.markdown(f"""
                    <div style="display:flex; align-items:center; gap:14px; padding:10px 0;
                                border-bottom:1px solid rgba(255,255,255,0.05);">
                        <div style="color:{plan['color']}; font-weight:bold; min-width:28px;">{idx+1}.</div>
                        <div style="flex:1;">
                            <span style="color:white; font-weight:600;">{ex['name']}</span>
                            <span style="color:{plan['color']}; font-size:0.82rem; margin-left:10px;">{ex['sets']}</span>
                            <div style="color:#666; font-size:0.78rem; margin-top:2px;">💡 {ex['tip']} &nbsp;·&nbsp; {ex['muscle']}</div>
                        </div>
                        <div style="color:#555; font-size:0.78rem; white-space:nowrap;">{ex['rest']}</div>
                    </div>
                    """, unsafe_allow_html=True)

    # Weekly strip
    st.markdown("---")
    st.markdown("### 📆 Weekly Overview")
    day_cols = st.columns(7)
    for i, (col, name) in enumerate(zip(day_cols, ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])):
        plan = WEEKLY_PLAN[i]
        is_today = i == today
        with col:
            st.markdown(f"""
            <div style="text-align:center; padding:12px 6px;
                        background:{'rgba(51,102,255,0.2)' if is_today else 'rgba(30,32,40,0.7)'};
                        border:{'2px solid #3366ff' if is_today else f'1px solid {plan["color"]}33'};
                        border-radius:12px;">
                <div style="font-size:0.7rem; color:{'#3366ff' if is_today else '#888'}; font-weight:{'bold' if is_today else 'normal'};">{name}</div>
                <div style="font-size:1.3rem; margin:4px 0;">{plan['theme'].split()[0]}</div>
                <div style="font-size:0.65rem; color:#666;">{len(plan['exercises'])} exercises</div>
            </div>
            """, unsafe_allow_html=True)



def display_workout_hub():
    """Workout Hub: Custom Workout Creator + Calorie Tracker + Workout History"""
    st.markdown("<h2 class='sub-header'>🏆 Workout Hub</h2>", unsafe_allow_html=True)

    hub_tab1, hub_tab2, hub_tab3 = st.tabs(["📊 Calorie Tracker", "🛠️ Custom Workouts", "📅 Workout History"])

    # ── TAB 1: CALORIE TRACKER ─────────────────────────────────────────────
    with hub_tab1:
        st.markdown("### 🔥 Calorie Tracker")
        st.markdown("""
        <div style='background:rgba(255,165,0,0.07); border:1px solid rgba(255,165,0,0.2);
                    border-radius:12px; padding:12px 16px; margin-bottom:20px; font-size:0.88rem; color:#ccc;'>
            ⚡ <strong style="color:#ffaa00;">Auto-tracking is ON.</strong>
            Every exercise you complete in the <strong>Exercise Plan</strong> is automatically logged here.
            You can also manually add any exercise done outside the app.
        </div>""", unsafe_allow_html=True)

        if 'calorie_log' not in st.session_state:
            st.session_state.calorie_log = []

        today_str = datetime.now().strftime("%Y-%m-%d")
        today_log = [e for e in st.session_state.calorie_log if e["date"] == today_str]
        today_cals = sum(e["calories"] for e in today_log)
        week_cals = sum(e["calories"] for e in st.session_state.calorie_log
                       if e["date"] >= (datetime.now() - timedelta(days=7)).strftime("%Y-%m-%d"))
        cal_goal = 500
        goal_pct = min(int((today_cals / cal_goal) * 100), 100)

        # ── SUMMARY CARDS ─────────────────────────────────────────────────
        sum1, sum2, sum3 = st.columns(3)
        with sum1:
            st.markdown(f"""
            <div style="background:linear-gradient(135deg,rgba(255,165,0,0.14),rgba(255,80,0,0.08));
                        border:1px solid rgba(255,165,0,0.3); border-radius:18px; padding:20px; text-align:center;">
                <div style="font-size:0.72rem; color:#888; text-transform:uppercase; letter-spacing:1px; margin-bottom:6px;">Today's Burn</div>
                <div style="font-size:2.6rem; font-weight:900; color:#ffaa00; line-height:1;">{today_cals}</div>
                <div style="font-size:0.8rem; color:#888; margin-top:4px;">kcal</div>
                <div style="background:rgba(255,255,255,0.07); border-radius:20px; height:6px; margin:10px 0 4px; overflow:hidden;">
                    <div style="width:{goal_pct}%; height:100%;
                                background:linear-gradient(90deg,#ff8c00,#ffcc00); border-radius:20px;"></div>
                </div>
                <div style="font-size:0.72rem; color:#ffaa00;">{goal_pct}% of {cal_goal} kcal goal</div>
            </div>""", unsafe_allow_html=True)
        with sum2:
            st.markdown(f"""
            <div style="background:rgba(30,32,40,0.9); border:1px solid rgba(255,255,255,0.07);
                        border-radius:18px; padding:20px; text-align:center;">
                <div style="font-size:0.72rem; color:#888; text-transform:uppercase; letter-spacing:1px; margin-bottom:6px;">This Week</div>
                <div style="font-size:2.6rem; font-weight:900; color:white; line-height:1;">{week_cals}</div>
                <div style="font-size:0.8rem; color:#888; margin-top:4px;">kcal total</div>
            </div>""", unsafe_allow_html=True)
        with sum3:
            auto_count = sum(1 for e in today_log if "Auto-logged" in e.get("note",""))
            manual_count = len(today_log) - auto_count
            st.markdown(f"""
            <div style="background:rgba(30,32,40,0.9); border:1px solid rgba(255,255,255,0.07);
                        border-radius:18px; padding:20px; text-align:center;">
                <div style="font-size:0.72rem; color:#888; text-transform:uppercase; letter-spacing:1px; margin-bottom:6px;">Today's Exercises</div>
                <div style="font-size:2.6rem; font-weight:900; color:#00cc66; line-height:1;">{len(today_log)}</div>
                <div style="font-size:0.78rem; color:#555; margin-top:4px;">
                    {auto_count} auto · {manual_count} manual
                </div>
            </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # ── TODAY'S LOG ──────────────────────────────────────────────────
        col_log, col_add = st.columns([1.6, 1])

        with col_log:
            st.markdown("#### Today's Exercise Log")
            if not today_log:
                st.markdown("""
                <div style="background:rgba(20,22,30,0.8); border:1px dashed rgba(255,255,255,0.08);
                            border-radius:12px; padding:30px; text-align:center;">
                    <div style="font-size:2rem; margin-bottom:10px;">🏋️</div>
                    <div style="color:#888; font-size:0.9rem;">No exercises yet today.</div>
                    <div style="color:#555; font-size:0.8rem; margin-top:6px;">Complete exercises in the Exercise Plan tab — they'll appear here automatically.</div>
                </div>""", unsafe_allow_html=True)
            else:
                for entry in today_log:
                    is_auto = "Auto-logged" in entry.get("note", "")
                    badge_color = "#3366ff" if is_auto else "#9933ff"
                    badge_text = "AUTO" if is_auto else "MANUAL"
                    col_e, col_c, col_del = st.columns([4, 1, 0.5])
                    with col_e:
                        st.markdown(f"""
                        <div style="display:flex; align-items:center; gap:12px; padding:9px 0;
                                    border-bottom:1px solid rgba(255,255,255,0.04);">
                            <div style="text-align:center; min-width:38px;">
                                <div style="color:#888; font-size:0.72rem;">{entry["time"]}</div>
                                <div style="background:{badge_color}22; color:{badge_color}; font-size:0.58rem;
                                            font-weight:700; padding:1px 5px; border-radius:6px; margin-top:2px;
                                            letter-spacing:0.5px;">{badge_text}</div>
                            </div>
                            <div style="flex:1;">
                                <div style="color:white; font-size:0.9rem; font-weight:600;">{entry["name"]}</div>
                                <div style="color:#555; font-size:0.75rem; margin-top:2px;">{entry["sets"] if isinstance(entry["sets"], str) else str(entry["sets"]) + " sets"}{" · " + entry["note"] if entry.get("note") and "Auto-logged" not in entry["note"] else ""}</div>
                            </div>
                        </div>""", unsafe_allow_html=True)
                    with col_c:
                        st.markdown(f"<div style='color:#ffaa00; font-weight:700; font-size:0.95rem; padding-top:12px;'>🔥 {entry['calories']}</div>", unsafe_allow_html=True)
                    with col_del:
                        if st.button("✕", key=f"del_log_{id(entry)}", help="Remove entry"):
                            st.session_state.calorie_log.remove(entry)
                            st.rerun()

        with col_add:
            st.markdown("#### ➕ Add Manual Entry")
            st.markdown("<div style='color:#888; font-size:0.8rem; margin-bottom:10px;'>For exercises done outside this app — gym, sports, outdoor runs, etc.</div>", unsafe_allow_html=True)

            MANUAL_EXERCISE_CALS = {
                "Running (30 min)": 300, "Cycling (30 min)": 250,
                "Swimming (30 min)": 280, "Jump Rope (10 min)": 120,
                "HIIT Class (45 min)": 400, "Yoga (60 min)": 180,
                "Weight Training (45 min)": 220, "Football / Basketball (30 min)": 280,
                "Badminton / Tennis (30 min)": 240, "Dancing (30 min)": 180,
                "Hiking (60 min)": 350, "Custom": 0,
            }

            manual_ex = st.selectbox("Activity", list(MANUAL_EXERCISE_CALS.keys()), key="manual_ex_select")
            if manual_ex == "Custom":
                manual_name = st.text_input("Activity name", key="manual_custom_name")
                manual_cals = st.number_input("Calories", min_value=1, max_value=2000, value=100, key="manual_custom_cals")
                final_manual_name = manual_name or "Custom Activity"
                final_manual_cals = manual_cals
            else:
                final_manual_name = manual_ex
                final_manual_cals = st.number_input(
                    "Calories (adjust if needed)",
                    min_value=1, max_value=2000,
                    value=MANUAL_EXERCISE_CALS[manual_ex],
                    key="manual_cal_override"
                )
            manual_note = st.text_input("Note", placeholder="e.g. morning jog", key="manual_note")

            if st.button("Add to Log", use_container_width=True, type="primary"):
                st.session_state.calorie_log.insert(0, {
                    "time": datetime.now().strftime("%H:%M"),
                    "date": datetime.now().strftime("%Y-%m-%d"),
                    "name": final_manual_name,
                    "sets": "1 session",
                    "calories": final_manual_cals,
                    "note": manual_note or "",
                })
                st.success(f"Added {final_manual_cals} kcal!")
                st.rerun()

        # ── 7-DAY CHART ───────────────────────────────────────────────────
        if st.session_state.calorie_log:
            st.markdown("---")
            st.markdown("#### 📊 7-Day Calorie Burn")
            df_log = pd.DataFrame(st.session_state.calorie_log)
            df_log['date'] = pd.to_datetime(df_log['date'])
            df_daily = df_log.groupby('date')['calories'].sum().reset_index()
            date_range = pd.date_range(end=datetime.now().date(), periods=7)
            df_full = pd.DataFrame({'date': date_range})
            df_full = df_full.merge(df_daily, on='date', how='left').fillna(0)

            fig = go.Figure(go.Bar(
                x=df_full['date'].dt.strftime('%a %d'),
                y=df_full['calories'],
                marker=dict(
                    color=df_full['calories'],
                    colorscale=[[0, 'rgba(255,140,0,0.3)'], [1, '#ffaa00']],
                    line=dict(width=0)
                ),
                text=[f"{int(v)}" if v > 0 else "" for v in df_full['calories']],
                textposition='outside',
            ))
            fig.add_hline(y=cal_goal, line_dash="dash", line_color="#ff4444",
                         annotation_text=f"Goal: {cal_goal} kcal", annotation_position="top right")
            fig.update_layout(
                paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                font_color='#a0a0a0', height=260,
                margin=dict(l=0, r=0, t=30, b=0),
                xaxis=dict(showgrid=False),
                yaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)'),
            )
            st.plotly_chart(fig, use_container_width=True)

        # ── TAB 2: CUSTOM WORKOUT CREATOR ─────────────────────────────────────
    with hub_tab2:
        st.markdown("### Build Your Own Workout")
        st.markdown("<div style='color:#888; font-size:0.9rem; margin-bottom:20px;'>Create a custom routine from scratch. Save it and launch it anytime from the Exercise Plan tab.</div>", unsafe_allow_html=True)

        EXERCISE_LIBRARY = {
            "Upper Body": [
                "Push-Ups", "Wide Push-Ups", "Diamond Push-Ups", "Pike Push-Ups",
                "Dumbbell Shoulder Press", "Lateral Raises", "Front Raises",
                "Bent-Over Rows", "Single-Arm Rows", "Seated Cable Rows",
                "Tricep Dips", "Skull Crushers", "Tricep Kickbacks",
                "Bicep Curls", "Hammer Curls", "Concentration Curls",
                "Arnold Press", "Upright Rows", "Face Pulls",
                "Pull-Ups", "Chin-Ups", "Lat Pulldown",
                "Dumbbell Bench Press", "Incline Press", "Chest Flyes",
            ],
            "Lower Body": [
                "Barbell Squats", "Goblet Squat", "Sumo Squat", "Bulgarian Split Squat",
                "Romanian Deadlifts", "Conventional Deadlifts", "Sumo Deadlift",
                "Walking Lunges", "Reverse Lunges", "Side Lunges",
                "Calf Raises", "Seated Calf Raises", "Single-Leg Calf Raises",
                "Glute Bridges", "Hip Thrusts", "Donkey Kicks",
                "Box Step-Ups", "Box Jumps", "Jump Squats",
                "Leg Press", "Leg Curls", "Leg Extensions",
            ],
            "Core": [
                "Plank Hold", "Side Plank", "Reverse Plank",
                "Russian Twists", "Bicycle Crunches", "Dead Bug",
                "Mountain Climbers", "Hollow Body Hold", "V-Ups",
                "Hanging Leg Raises", "Cable Crunches", "Ab Wheel Rollouts",
                "Flutter Kicks", "Scissor Kicks", "Toe Touches",
            ],
            "Cardio & HIIT": [
                "Burpees", "Jump Rope", "High Knees", "Sprint Intervals",
                "Lateral Shuffles", "Medicine Ball Slams", "Battle Ropes",
                "Jumping Jacks", "Squat Jumps", "Tuck Jumps",
                "Stair Climbs", "Rowing Machine (500m)", "Assault Bike (Calories)",
                "Box Jumps", "Sled Push", "Kettlebell Swings",
            ],
            "Mobility & Recovery": [
                "Foam Rolling", "Light Yoga Flow", "Hip Flexor Stretches",
                "Thoracic Rotations", "Brisk Walk", "Gentle Walk",
                "Full Body Stretching", "Breathwork / Meditation",
                "Child's Pose", "Pigeon Pose", "World's Greatest Stretch",
                "90/90 Hip Stretch", "Cat-Cow", "Thread the Needle",
            ],
        }

        col_builder, col_preview = st.columns([1.1, 1])

        with col_builder:
            workout_name = st.text_input("Workout Name", placeholder="e.g. My Push Day", key="new_workout_name")
            workout_color = st.color_picker("Theme Color", value="#3366ff", key="workout_color_picker")

            st.markdown("#### Add Exercise")
            category = st.selectbox("Category", list(EXERCISE_LIBRARY.keys()), key="ex_category")
            ex_from_lib = st.selectbox("Exercise", EXERCISE_LIBRARY[category], key="ex_from_lib")

            c1, c2 = st.columns(2)
            with c1:
                custom_sets = st.text_input("Sets / Duration", value="3 sets x 10 reps", key="custom_sets_input")
            with c2:
                custom_rest = st.text_input("Rest", value="60s rest", key="custom_rest_input")

            custom_tip = st.text_input("Form tip (optional)", placeholder="e.g. Keep core braced", key="custom_tip_input")
            custom_timer = st.number_input("Timer (seconds)", min_value=5, max_value=3600, value=60, key="custom_timer_input")
            custom_cal = st.number_input("Est. calories per set", min_value=1, max_value=200, value=8, key="custom_cal_input")

            if 'draft_exercises' not in st.session_state:
                st.session_state.draft_exercises = []

            col_add, col_clear = st.columns(2)
            with col_add:
                if st.button("Add to Workout", use_container_width=True, type="primary"):
                    st.session_state.draft_exercises.append({
                        "name": ex_from_lib,
                        "sets": custom_sets,
                        "rest": custom_rest,
                        "tip": custom_tip or "Focus on proper form",
                        "timer": custom_timer,
                        "muscle": category,
                        "difficulty": "Custom",
                        "calories": f"~{custom_cal} kcal/set",
                        "how_to": [
                            f"Perform {custom_sets} with controlled movement.",
                            "Maintain proper posture throughout.",
                            "Rest for the specified time between sets.",
                            "Focus on the muscle you are targeting.",
                            "Breathe steadily throughout each rep.",
                        ],
                        "common_mistakes": ["Rushing the movement", "Sacrificing form for reps"],
                        "youtube_id": "IODxDxX7oi4",
                    })
                    st.rerun()
            with col_clear:
                if st.button("Clear All", use_container_width=True):
                    st.session_state.draft_exercises = []
                    st.rerun()

        with col_preview:
            st.markdown("#### Preview")
            if not st.session_state.draft_exercises:
                st.markdown("""
                <div style="background:rgba(20,22,30,0.8); border:1px dashed rgba(255,255,255,0.1);
                            border-radius:14px; padding:40px; text-align:center; color:#555;">
                    Add exercises on the left to preview your workout
                </div>""", unsafe_allow_html=True)
            else:
                total_est_cals = sum(
                    int(e['calories'].replace('~','').replace(' kcal/set','').strip())
                    for e in st.session_state.draft_exercises
                )
                st.markdown(f"""
                <div style="background:rgba(30,32,40,0.9); border:1px solid {workout_color}44;
                            border-radius:14px; padding:16px; margin-bottom:12px;">
                    <div style="font-size:1rem; font-weight:700; color:white; margin-bottom:4px;">
                        {workout_name or 'Untitled Workout'}
                    </div>
                    <div style="font-size:0.8rem; color:#888;">{len(st.session_state.draft_exercises)} exercises · ~{total_est_cals} kcal total</div>
                </div>""", unsafe_allow_html=True)

                for i, ex in enumerate(st.session_state.draft_exercises):
                    col_ex, col_rm = st.columns([5, 0.7])
                    with col_ex:
                        st.markdown(f"""
                        <div style="display:flex; align-items:center; gap:10px; padding:8px 0;
                                    border-bottom:1px solid rgba(255,255,255,0.05);">
                            <div style="color:{workout_color}; font-weight:700; min-width:20px; font-size:0.85rem;">{i+1}.</div>
                            <div>
                                <div style="color:white; font-size:0.88rem; font-weight:600;">{ex['name']}</div>
                                <div style="color:{workout_color}; font-size:0.75rem;">{ex['sets']} · {ex['rest']}</div>
                            </div>
                        </div>""", unsafe_allow_html=True)
                    with col_rm:
                        if st.button("x", key=f"rm_draft_{i}", help="Remove"):
                            st.session_state.draft_exercises.pop(i)
                            st.rerun()

        st.markdown("---")
        col_save, col_launch = st.columns(2)
        with col_save:
            save_disabled = not (workout_name and st.session_state.draft_exercises)
            if st.button("Save Workout", use_container_width=True, type="primary", disabled=save_disabled):
                st.session_state.custom_workouts[workout_name] = {
                    "theme": f"Custom: {workout_name}",
                    "color": workout_color,
                    "exercises": st.session_state.draft_exercises.copy(),
                }
                st.success(f"'{workout_name}' saved!")
                st.session_state.draft_exercises = []
                st.rerun()

        with col_launch:
            launch_disabled = not (workout_name and st.session_state.draft_exercises)
            if st.button("Save & Launch Now", use_container_width=True, disabled=launch_disabled):
                st.session_state.custom_workouts[workout_name] = {
                    "theme": f"Custom: {workout_name}",
                    "color": workout_color,
                    "exercises": st.session_state.draft_exercises.copy(),
                }
                st.session_state.current_custom_workout = workout_name
                st.session_state.workout_mode = True
                st.session_state.workout_ex_idx = 0
                st.session_state.workout_day = 999
                st.session_state.workout_phase = "exercise"
                st.session_state.workout_timer_running = False
                st.session_state.workout_timer_remaining = st.session_state.draft_exercises[0]["timer"]
                st.session_state.workout_start_time = datetime.now()
                st.session_state.workout_session_id = int(time.time())
                st.session_state.draft_exercises = []
                st.session_state.active_tab = "Exercise Plan"
                st.rerun()

        if st.session_state.custom_workouts:
            st.markdown("---")
            st.markdown("#### Your Saved Workouts")
            for wname, wdata in list(st.session_state.custom_workouts.items()):
                col_wn, col_wl, col_wd = st.columns([3, 1, 0.6])
                with col_wn:
                    st.markdown(f"""
                    <div style="padding:10px 0;">
                        <div style="color:white; font-weight:600;">{wname}</div>
                        <div style="color:{wdata['color']}; font-size:0.78rem;">{len(wdata['exercises'])} exercises</div>
                    </div>""", unsafe_allow_html=True)
                with col_wl:
                    if st.button("Launch", key=f"launch_custom_{wname}", use_container_width=True, type="primary"):
                        st.session_state.current_custom_workout = wname
                        st.session_state.workout_mode = True
                        st.session_state.workout_ex_idx = 0
                        st.session_state.workout_day = 999
                        st.session_state.workout_phase = "exercise"
                        st.session_state.workout_timer_running = False
                        st.session_state.workout_timer_remaining = wdata["exercises"][0]["timer"]
                        st.session_state.workout_start_time = datetime.now()
                        st.session_state.workout_session_id = int(time.time())
                        st.session_state.active_tab = "Exercise Plan"
                        st.rerun()
                with col_wd:
                    if st.button("Del", key=f"del_custom_{wname}", help="Delete workout"):
                        del st.session_state.custom_workouts[wname]
                        st.rerun()

    # ── TAB 3: WORKOUT HISTORY ────────────────────────────────────────────
    with hub_tab3:
        st.markdown("### Workout History")

        if not st.session_state.workout_history:
            st.markdown("""
            <div style="background:rgba(20,22,30,0.8); border:1px dashed rgba(255,255,255,0.1);
                        border-radius:16px; padding:60px; text-align:center;">
                <div style="font-size:3rem; margin-bottom:16px;">🏋️</div>
                <div style="color:#888; font-size:1rem;">No workouts completed yet.</div>
                <div style="color:#555; font-size:0.85rem; margin-top:8px;">Complete a workout from the Exercise Plan tab to see your history here.</div>
            </div>""", unsafe_allow_html=True)
        else:
            total_workouts = len(st.session_state.workout_history)
            total_cals_all = sum(w['total_calories'] for w in st.session_state.workout_history)
            total_mins = sum(w['duration_mins'] for w in st.session_state.workout_history)
            total_exs = sum(w['exercises_count'] for w in st.session_state.workout_history)

            s1, s2, s3, s4 = st.columns(4)
            stat_data = [
                (s1, "🏆", total_workouts, "Workouts", "#3366ff"),
                (s2, "🔥", total_cals_all, "Total kcal", "#ffaa00"),
                (s3, "⏱", total_mins, "Total Mins", "#00cc66"),
                (s4, "💪", total_exs, "Exercises Done", "#ff3366"),
            ]
            for col, icon, val, label, color in stat_data:
                with col:
                    st.markdown(f"""
                    <div style="background:rgba(30,32,40,0.9); border:1px solid {color}33;
                                border-radius:14px; padding:16px; text-align:center;">
                        <div style="font-size:1.8rem;">{icon}</div>
                        <div style="font-size:1.6rem; font-weight:900; color:{color};">{val}</div>
                        <div style="font-size:0.75rem; color:#888;">{label}</div>
                    </div>""", unsafe_allow_html=True)

            unique_dates = sorted(set(w['date'] for w in st.session_state.workout_history), reverse=True)
            streak = 0
            for i, d in enumerate(unique_dates):
                expected = (datetime.now() - timedelta(days=i)).strftime("%Y-%m-%d")
                if d == expected:
                    streak += 1
                else:
                    break

            st.markdown(f"""
            <div style="background:linear-gradient(135deg,rgba(255,215,0,0.1),rgba(255,165,0,0.08));
                        border:1px solid rgba(255,215,0,0.25); border-radius:14px; padding:16px;
                        text-align:center; margin:16px 0;">
                <div style="font-size:1.8rem;">🔥</div>
                <div style="font-size:1.4rem; font-weight:800; color:#ffd700;">{streak}-Day Streak!</div>
                <div style="font-size:0.8rem; color:#888; margin-top:4px;">Keep showing up every day</div>
            </div>""", unsafe_allow_html=True)

            st.markdown("#### Calories Burned Over Time")
            df_hist = pd.DataFrame(st.session_state.workout_history)
            df_hist['date'] = pd.to_datetime(df_hist['date'])
            df_cal_by_date = df_hist.groupby('date')['total_calories'].sum().reset_index()

            fig_h = go.Figure()
            fig_h.add_trace(go.Scatter(
                x=df_cal_by_date['date'],
                y=df_cal_by_date['total_calories'],
                mode='lines+markers',
                line=dict(color='#ff8c00', width=3, shape='spline'),
                fill='tozeroy',
                fillcolor='rgba(255,140,0,0.08)',
                marker=dict(size=8, color='#ffaa00'),
            ))
            fig_h.update_layout(
                paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                font_color='#a0a0a0', height=260,
                margin=dict(l=0, r=0, t=10, b=0),
                xaxis=dict(showgrid=False),
                yaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)', title="kcal"),
            )
            st.plotly_chart(fig_h, use_container_width=True)

            st.markdown("#### Session Log")
            for i, session in enumerate(st.session_state.workout_history):
                label = f"{session['date']} {session['time']}  ·  {session['theme']}  ·  {session['total_calories']} kcal  ·  {session['duration_mins']} min"
                with st.expander(label, expanded=(i == 0)):
                    col_d, col_s = st.columns(2)
                    with col_d:
                        st.markdown(f"""
                        <div style="background:rgba(20,22,30,0.9); border:1px solid rgba(255,255,255,0.06);
                                    border-radius:12px; padding:14px;">
                            <div style="display:flex; justify-content:space-between; margin-bottom:8px;">
                                <span style="color:#888; font-size:0.8rem;">Day</span>
                                <span style="color:white; font-size:0.85rem;">{session['day_name']}</span>
                            </div>
                            <div style="display:flex; justify-content:space-between; margin-bottom:8px;">
                                <span style="color:#888; font-size:0.8rem;">Duration</span>
                                <span style="color:white; font-size:0.85rem;">{session['duration_mins']} min</span>
                            </div>
                            <div style="display:flex; justify-content:space-between; margin-bottom:8px;">
                                <span style="color:#888; font-size:0.8rem;">Exercises</span>
                                <span style="color:white; font-size:0.85rem;">{session['exercises_count']}</span>
                            </div>
                            <div style="display:flex; justify-content:space-between;">
                                <span style="color:#888; font-size:0.8rem;">Calories</span>
                                <span style="color:#ffaa00; font-weight:700;">🔥 {session['total_calories']} kcal</span>
                            </div>
                        </div>""", unsafe_allow_html=True)
                    with col_s:
                        st.markdown("<div style='color:#888; font-size:0.78rem; margin-bottom:8px;'>Exercises Completed</div>", unsafe_allow_html=True)
                        for ex_name in session['exercises']:
                            st.markdown(f"<div style='color:#ccc; font-size:0.83rem; padding:3px 0; border-bottom:1px solid rgba(255,255,255,0.04);'>✓ {ex_name}</div>", unsafe_allow_html=True)

            st.markdown("---")
            if st.button("Clear All History", use_container_width=False):
                st.session_state.workout_history = []
                st.rerun()


# Main app function
def main():
    # Initialize login state
    if 'logged_in' not in st.session_state:
        st.session_state.logged_in = False

    # If not logged in, show auth page and stop
    if not st.session_state.logged_in:
        display_auth_page()
        return

    # ── PROFILE PICKER (Netflix-style) ────────────────────────────
    # Ensure the account has at least one profile
    email = get_user_email(st.session_state.user_info)
    if email:
        _ensure_default_profile(email, st.session_state.user_info)

    if not st.session_state.get("profile_selected", False):
        display_profile_picker()
        return

    # Active profile must exist
    profile = st.session_state.get("active_profile")
    if not profile:
        st.session_state.profile_selected = False
        st.rerun()
        return

    # --- ADD THIS HERE ---
    if 'all_chats' not in st.session_state:
        st.session_state.all_chats = {"Chat 1": []}
    if 'current_chat_id' not in st.session_state:
        st.session_state.current_chat_id = "Chat 1"
    if 'active_tab' not in st.session_state:
        st.session_state.active_tab = "Dashboard"
    # ----------------------
    
    
    
    # --- LOGGED IN VIEW ---
    profile   = st.session_state.get("active_profile", {})
    user_name = profile.get("name", st.session_state.user_info.get('name', ''))
    
    # --- STEP 1: UPDATED CSS (ALLOW SIDEBAR) ---
    st.markdown("""
    <style>
        /* Removed the 'display: none' for stSidebar to show your profile */
        .main .block-container { padding-top: 2rem; }
        
        .stAppHeader {
            background-color: #0e1117;
            border-bottom: 1px solid #3366ff44;
        }
    </style>
    """, unsafe_allow_html=True)

    # --- STEP 2: CALL THE SIDEBAR PROFILE + CHAT LIST (only on Health Assistant) ---
    display_sidebar_profile()
    if st.session_state.get('active_tab') == "Health Assistant":
        display_chat_sidebar()

    # Header Section
    st.markdown(f"### {greet_user()}, {user_name}! 👋")

    # --- THE GUIDED WORKFLOW ---
    if st.session_state.health_data.empty:
        st.info("Welcome to your Health Hub! Let's start by analyzing your data.")
        display_file_upload()
    else:
        # Custom single-click navigation using buttons + session state
        tabs = ["Dashboard", "Health Status", "Health Insights", "Exercise Plan", "Workout Hub", "Health Assistant", "Upload Data"]
        tab_icons = {"Dashboard": "🏠", "Health Status": "❤️", "Health Insights": "📊", "Exercise Plan": "🏋️", "Workout Hub": "🏆", "Health Assistant": "🤖", "Upload Data": "📤"}

        nav_cols = st.columns(len(tabs))
        for i, tab in enumerate(tabs):
            with nav_cols[i]:
                is_active = st.session_state.active_tab == tab
                if st.button(
                    f"{tab_icons[tab]} {tab}",
                    key=f"nav_{tab}",
                    use_container_width=True,
                    type="primary" if is_active else "secondary"
                ):
                    st.session_state.active_tab = tab
                    st.rerun()

        st.markdown("---")

        active = st.session_state.active_tab
        if active == "Dashboard":
            display_dashboard()
        elif active == "Health Status":
            display_health_status()
        elif active == "Health Insights":
            display_health_insights()
        elif active == "Exercise Plan":
            display_exercise_plan()
        elif active == "Workout Hub":
            display_workout_hub()
        elif active == "Health Assistant":
            display_health_assistant()
        elif active == "Upload Data":
            display_file_upload()

    st.markdown("<br><br><p style='text-align: center; color: #666;'>Personal Health Dashboard v1.0</p>", unsafe_allow_html=True)

if __name__ == "__main__":
    main()