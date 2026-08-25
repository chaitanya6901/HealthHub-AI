# ❤️ HealthHub — AI-Powered Personal Health Dashboard

**HealthHub** is a full-featured personal health tracking web application built with **Streamlit** and powered by **Google Gemini AI**. It lets users register, create multiple family profiles (Netflix-style), upload health data, visualize trends with interactive charts, follow guided workout plans with built-in timers and video tutorials, track calories, and chat with an AI health assistant that understands their data.

---

## ✨ Features

### 🔐 Authentication & Profiles
- **Landing page** with hero section and feature highlights
- **Register / Login / Reset Password** flows with validation
  - Email domain check (Gmail, Outlook, Yahoo, iCloud)
  - Country-code-aware phone validation (20 countries)
  - Strong password policy (8+ chars, number + symbol)
  - SHA-256 hashed passwords stored locally in `users.json`
- **Netflix-style profile picker** ("Who's using HealthHub?") supporting up to **5 sub-profiles per account**
- Illustrated **DiceBear avatars** with a visual avatar picker
- Per-profile session isolation — each profile has its own health data, chats, workout history, and calorie log

### 🏠 Dashboard
- Animated count-up metric cards (Steps, Distance, Calories, Weight, Pulse, Sleep, Water, BMI)
- Overall daily goal completion progress bar with motivational messages
- Achievement badges (Step Master, Hydration Hero, Rest King, Steady Pulse)
- Auto-animated 7-day step trend chart

### ❤️ Health Status & Recommendations
- Radial **health score gauge** (0–100) computed from steps, sleep, water, and heart rate
- Status classification: Good / Moderate / Needs Improvement
- Personalized recommendations + status-based **diet plans**
- 7-day averages grid

### 📊 Health Insights & Analytics
- Daily, weekly, and monthly aggregated trends for 7 metrics
- Line / Bar / Histogram chart styles with auto-play animations
- **Health Goal Simulator ("What-If?")** — adjust sliders to preview predicted health score and advice
- Export reports as **CSV, Excel, or JSON**

### 📤 Smart Data Upload
- Supports **CSV, XLSX, JSON**
- Case-insensitive column detection with fuzzy mapping (`Step Count` → `steps`, `BPM` → `heart_rate`, etc.)
- `DD-MM-YYYY` date parsing support, data preview before loading, replace-or-append options
- Automatic metric derivation (steps ↔ distance ↔ calories ↔ heart rate)

### 🏋️ Exercise Plan
- Full **7-day weekly plan**: Upper Body → Lower Body → Mobility → Cardio & Core → Full Body Compound → HIIT & Agility → Rest & Restore
- Full-screen **active workout mode** with:
  - Embedded YouTube tutorial per exercise
  - Step-by-step cues + common mistakes to avoid
  - SVG circular rest timer with start/pause/reset/skip
  - Progress bar and mini exercise checklist
- Auto-calorie logging when exercises are completed

### 🏆 Workout Hub
- **Calorie Tracker** — today/week burn summary, goal progress, manual activity entries, 7-day burn chart
- **Custom Workout Creator** — build routines from a 100+ exercise library with theme colors; save or launch instantly
- **Workout History** — totals, day-streak counter, calories-over-time chart, expandable session logs

### 🤖 Health Assistant (Gemini AI)
- Multi-chat sidebar (new chat, delete chat, previews)
- Quick-action chips: Diet Plan · Workout · My Trends · Daily Log
- Context-aware responses using your profile + recent health data
- **File attachments** — upload lab reports/photos for analysis (PDF/image support)
- Robust API handling: throttling, exponential-backoff retries (tenacity), thread locks, response caching (1h TTL)

---

## 🛠️ Tech Stack

| Category | Technology |
|---|---|
| Framework | Streamlit |
| Language | Python 3.10+ |
| Data | Pandas, NumPy |
| Charts | Plotly, Matplotlib, Seaborn |
| AI | Google Gemini 2.5 Flash (`google-genai` SDK) |
| Resilience | Tenacity (retry/backoff) |
| Excel export | XlsxWriter |

## 📁 Project Structure

```
CAPSTONE PROJECT/
├── project.py                    # Entire application (UI, auth, analytics, workouts, AI)
├── requirements.txt              # Python dependencies
├── users.json                    # Local user database (auto-created, hashed passwords)
├── sample_health_data.csv        # Test data — 30 days of realistic health metrics
├── sample_health_data_1year.csv  # Test data — 365 days with seasonal patterns
├── .streamlit/
│   └── secrets.toml              # GEMINI_API_KEY (never commit this!)
└── venv/                         # Virtual environment
```

---

## 🚀 Getting Started

### Prerequisites
- Python 3.10 or newer
- A Google Gemini API key — get one free at [Google AI Studio](https://aistudio.google.com/apikey)

### Installation

1. **Clone the repository**
   ```bash
   git clone <your-repo-url>
   cd "CAPSTONE PROJECT"
   ```

2. **Create a virtual environment**
   ```bash
   python -m venv venv
   # Windows
   venv\Scripts\activate
   # macOS/Linux
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure the Gemini API key**

   Create `.streamlit/secrets.toml`:
   ```toml
   GEMINI_API_KEY = "your_api_key_here"
   ```

5. **Run the app**
   ```bash
   streamlit run project.py
   ```

6. Open `http://localhost:8501`, register an account, pick a profile, and **upload your health data** (CSV/XLSX/JSON) to unlock all sections.

### Expected CSV Format

The uploader is flexible, but ideally columns look like:

| Date | Steps | Distance_km | Calories_Burned | Heart_Rate | Weight_kg | Sleep_Hours | Water_Intake_Liters | Mood |
|---|---|---|---|---|---|---|---|---|
| 01-08-2026 | 9500 | 7.2 | 380 | 74 | 70 | 7.5 | 2.4 | Good |

Missing columns are filled automatically, and common aliases are mapped.

### 🧪 Sample Test Data

Two ready-to-use CSV files ship with the project so you can test every feature immediately:

| File | Rows | Span | Best for testing |
|---|---|---|---|
| `sample_health_data.csv` | 30 days | 27 Jul – 25 Aug 2026 | Daily/weekly tabs, achievement badges, health score |
| `sample_health_data_1year.csv` | 365 days | 26 Aug 2025 – 25 Aug 2026 | Monthly overview, 30-day report filter, long-term trends |

The 1-year dataset includes realistic patterns: seasonal activity (summer peaks, winter dips), extra weekend steps, gradual weight loss (90 → 84.5 kg), higher summer water intake, and ~4% low-activity "sick days" — so charts and AI analysis have meaningful trends to detect.

**To test:** log in → go to **📤 Upload Data** → upload either file → check the data preview → **Confirm and Load Data**. The app runs an AI trend analysis automatically during loading.

---

## ⚙️ Configuration Notes

- **API key** must live in `.streamlit/secrets.toml` — never hardcode it.
- **User database** (`users.json`) is created next to `project.py`; it stores hashed passwords and profile definitions.
- **Rate limits**: The app throttles Gemini calls (sleep between requests) and retries on HTTP 429/5xx with exponential backoff — suitable for free-tier usage.
- **Matplotlib backend** is forced to `Agg` at startup for Windows compatibility.
- Session data (chats, workout history, calorie logs) is kept **per profile in memory** — refresh clears them; uploaded health data persists only within the session too.

## 🔒 Security Disclaimer

> This is an educational capstone project. Passwords are hashed but there's no salt, sessions aren't persistent across restarts, and the AI assistant is **not a medical professional** — always consult a doctor for real health decisions.

---

## 📜 License

This project was developed as part of an academic capstone. Feel free to use and modify for learning purposes.
