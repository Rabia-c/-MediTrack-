import os
import io
import csv
import sqlite3
import base64
from datetime import datetime, date, time, timedelta
from pathlib import Path

import requests
import streamlit as st
from groq import Groq
from gtts import gTTS

# ============================================================
# MediTrack — single-user medicine management demo
# ============================================================
st.set_page_config(page_title="MediTrack", page_icon="✚", layout="wide")
DB_PATH = Path("meditrack.db")
CHAT_MODEL = "openai/gpt-oss-120b"
VISION_MODEL = os.getenv("GROQ_VISION_MODEL", "meta-llama/llama-4-scout-17b-16e-instruct")
WHISPER_MODEL = "whisper-large-v3"

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@500;600;700;800&display=swap');

:root {
    --navy: #14263D;
    --navy2: #1D3854;
    --teal: #16A6A1;
    --teal-dark: #118C88;
    --teal-light: #E7F7F5;
    --ink: #182B40;
    --muted: #718096;
    --line: #E7EDF2;
    --surface: #FFFFFF;
    --canvas: #F5F8FA;
}
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.stApp { background: var(--canvas); color: var(--ink); }
.block-container { padding-top: 1.4rem; padding-bottom: 2.8rem; max-width: 1450px; }
h1, h2, h3, h4 { color: var(--ink); font-family: 'Manrope', sans-serif; }
h1 { font-weight: 800; letter-spacing: -1.1px; }
h2, h3 { font-weight: 750; letter-spacing: -.35px; }
p, label { color: var(--ink); }

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #14263D 0%, #1C3853 100%);
    border-right: 0;
}
[data-testid="stSidebar"] * { color: #F4F8FC; }
[data-testid="stSidebar"] [data-testid="stRadio"] label {
    padding: .58rem .72rem;
    border-radius: 10px;
    transition: background .15s ease;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
    background: rgba(255,255,255,.10);
}
[data-testid="stSidebar"] [data-testid="stRadio"] label p { color: #F4F8FC; }
[data-testid="stSidebar"] hr { border-color: rgba(255,255,255,.18); }
[data-testid="stSidebar"] .stCaption,
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
    color: #B9C8D8 !important;
}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color: #DCE7F0; }

.hero {
    background: linear-gradient(115deg, #14263D 0%, #214968 62%, #168F91 100%);
    border-radius: 22px;
    padding: 30px 32px;
    color: white;
    margin-bottom: 22px;
    box-shadow: 0 12px 28px rgba(20,38,61,.12);
}
.kicker, .hero .kicker {
    color: #A9F0E8;
    font-size: .72rem;
    font-weight: 800;
    letter-spacing: 1.8px;
    text-transform: uppercase;
    margin-bottom: 9px;
}
.hero-title {
    color: white !important;
    font-family: 'Manrope', sans-serif;
    font-size: 2.15rem;
    font-weight: 800;
    letter-spacing: -1px;
    margin: 0;
}
.hero-sub { color: #DCEAF2 !important; margin: 7px 0 0; font-size: 1rem; max-width: 760px; }

.metric, div[data-testid="stMetric"] {
    background: white;
    border: 1px solid var(--line);
    padding: 17px 19px;
    border-radius: 17px;
    box-shadow: 0 5px 18px rgba(22,43,65,.035);
}
.metric-label, div[data-testid="stMetric"] label {
    color: #748397 !important;
    font-size: .82rem;
    font-weight: 700;
}
.metric-value, div[data-testid="stMetric"] [data-testid="stMetricValue"] {
    color: var(--navy);
    font-family: 'Manrope', sans-serif;
    font-size: 1.75rem;
    font-weight: 800;
}
.metric-note { color: #8492A0; font-size: 12px; }

.stButton > button, .stFormSubmitButton > button, .stDownloadButton > button {
    border-radius: 11px;
    border: 0;
    font-weight: 700;
    min-height: 2.65rem;
    background: var(--teal);
    color: white;
    transition: background .15s ease, transform .15s ease;
}
.stButton > button:hover, .stFormSubmitButton > button:hover, .stDownloadButton > button:hover {
    background: var(--teal-dark);
    color: white;
    border: 0;
}
.stButton > button:focus, .stFormSubmitButton > button:focus {
    box-shadow: 0 0 0 .2rem rgba(22,166,161,.20);
}
div[data-testid="stForm"],
[data-testid="stVerticalBlockBorderWrapper"] {
    background: white;
    border: 1px solid var(--line) !important;
    padding: 18px;
    border-radius: 17px !important;
    box-shadow: 0 5px 18px rgba(22,43,65,.025);
}
input, textarea, [data-baseweb="select"] > div {
    border-radius: 10px !important;
}
div[data-testid="stDataFrame"], div[data-testid="stTable"] { border-radius: 14px; }
.stTabs [data-baseweb="tab-list"] { gap: 8px; }
.stTabs [data-baseweb="tab"] { border-radius: 10px; padding: 8px 14px; }
.stAlert { border-radius: 12px; }
.pill {
    display: inline-block;
    background: #E7F7F5;
    color: #137C77 !important;
    border-radius: 999px;
    padding: 5px 10px;
    font-size: 11px;
    font-weight: 800;
    margin: 2px 2px 2px 0;
}
hr { border-color: var(--line); }
footer { visibility: hidden; }

@media (max-width: 700px) {
    .block-container { padding-left: 1rem; padding-right: 1rem; }
    .hero { padding: 23px 20px; border-radius: 17px; }
    .hero-title { font-size: 1.8rem; }
}
</style>
""", unsafe_allow_html=True)

# --------------------------- DATABASE ---------------------------
def db():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db():
    with db() as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS medicines(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL, ingredient TEXT DEFAULT '', strength TEXT DEFAULT '',
            form TEXT DEFAULT '', barcode TEXT DEFAULT '', quantity INTEGER DEFAULT 0,
            low_stock INTEGER DEFAULT 0, expiry TEXT DEFAULT '', schedule TEXT DEFAULT '',
            notes TEXT DEFAULT '', created_at TEXT NOT NULL, image BLOB)""")
        conn.execute("""CREATE TABLE IF NOT EXISTS reminders(
            id INTEGER PRIMARY KEY AUTOINCREMENT, medicine_id INTEGER,
            title TEXT NOT NULL, remind_date TEXT NOT NULL, remind_time TEXT NOT NULL,
            repeat_rule TEXT DEFAULT 'Once', completed INTEGER DEFAULT 0,
            created_at TEXT NOT NULL,
            FOREIGN KEY(medicine_id) REFERENCES medicines(id) ON DELETE SET NULL)""")
        conn.execute("""CREATE TABLE IF NOT EXISTS activity(
            id INTEGER PRIMARY KEY AUTOINCREMENT, category TEXT NOT NULL,
            details TEXT NOT NULL, created_at TEXT NOT NULL)""")
        conn.execute("""CREATE TABLE IF NOT EXISTS dose_events(
            id INTEGER PRIMARY KEY AUTOINCREMENT, reminder_id INTEGER,
            medicine_id INTEGER, medicine_name TEXT NOT NULL,
            scheduled_for TEXT NOT NULL, status TEXT NOT NULL,
            recorded_at TEXT NOT NULL,
            UNIQUE(reminder_id, scheduled_for))""")
        columns = {r[1] for r in conn.execute("PRAGMA table_info(medicines)")}
        if "image" not in columns:
            conn.execute("ALTER TABLE medicines ADD COLUMN image BLOB")
        conn.commit()


def log_event(category, details):
    with db() as conn:
        conn.execute("INSERT INTO activity(category,details,created_at) VALUES(?,?,?)",
                     (category, str(details)[:500], datetime.now().isoformat(timespec="minutes")))


def medicines_all():
    with db() as conn:
        return conn.execute("""SELECT id,name,ingredient,strength,form,barcode,quantity,
            low_stock,expiry,schedule,notes,image FROM medicines ORDER BY name COLLATE NOCASE""").fetchall()


def medicine_by_id(mid):
    with db() as conn:
        return conn.execute("SELECT id,name,ingredient,strength,form,barcode,quantity,low_stock,expiry,schedule,notes,image FROM medicines WHERE id=?", (mid,)).fetchone()


def save_medicine(data, med_id=None):
    with db() as conn:
        if med_id:
            conn.execute("""UPDATE medicines SET name=?,ingredient=?,strength=?,form=?,barcode=?,
                quantity=?,low_stock=?,expiry=?,schedule=?,notes=?,image=? WHERE id=?""", (*data, med_id))
        else:
            conn.execute("""INSERT INTO medicines(name,ingredient,strength,form,barcode,quantity,
                low_stock,expiry,schedule,notes,image,created_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)""",
                (*data, datetime.now().isoformat(timespec="minutes")))
    log_event("Medicine saved", data[0])


def remove_medicine(mid, name):
    with db() as conn:
        conn.execute("DELETE FROM reminders WHERE medicine_id=?", (mid,))
        conn.execute("DELETE FROM dose_events WHERE medicine_id=?", (mid,))
        conn.execute("DELETE FROM medicines WHERE id=?", (mid,))
    log_event("Medicine removed", name)


def reminders_all():
    with db() as conn:
        return conn.execute("""SELECT r.id,r.medicine_id,r.title,r.remind_date,r.remind_time,
            r.repeat_rule,r.completed,m.name FROM reminders r LEFT JOIN medicines m ON m.id=r.medicine_id
            ORDER BY r.remind_date,r.remind_time""").fetchall()


def add_reminder(mid, title, d, t, repeat):
    with db() as conn:
        conn.execute("INSERT INTO reminders(medicine_id,title,remind_date,remind_time,repeat_rule,created_at) VALUES(?,?,?,?,?,?)",
                     (mid, title, str(d), t.strftime("%H:%M"), repeat, datetime.now().isoformat(timespec="minutes")))
    log_event("Reminder created", f"{title} — {d} {t}")


def delete_reminder(rid):
    with db() as conn:
        conn.execute("DELETE FROM reminders WHERE id=?", (rid,))
        conn.execute("DELETE FROM dose_events WHERE reminder_id=?", (rid,))
    log_event("Reminder deleted", f"Reminder #{rid}")


def event_for(rid, scheduled_for):
    with db() as conn:
        return conn.execute("SELECT status FROM dose_events WHERE reminder_id=? AND scheduled_for=?", (rid, scheduled_for)).fetchone()


def record_dose(reminder, scheduled_for, status):
    rid, mid, title, _, _, _, _, medname = reminder
    with db() as conn:
        conn.execute("""INSERT INTO dose_events(reminder_id,medicine_id,medicine_name,scheduled_for,status,recorded_at)
            VALUES(?,?,?,?,?,?) ON CONFLICT(reminder_id,scheduled_for) DO UPDATE SET
            status=excluded.status, recorded_at=excluded.recorded_at""",
            (rid, mid, medname or title, scheduled_for, status, datetime.now().isoformat(timespec="minutes")))
    log_event(f"Dose {status.lower()}", f"{medname or title} — {scheduled_for}")


def dose_history():
    with db() as conn:
        return conn.execute("SELECT medicine_name,scheduled_for,status,recorded_at FROM dose_events ORDER BY scheduled_for DESC LIMIT 500").fetchall()


def activity_all():
    with db() as conn:
        return conn.execute("SELECT category,details,created_at FROM activity ORDER BY id DESC LIMIT 200").fetchall()


init_db()

# --------------------------- API / SECRETS ---------------------------
def secret_value(key, default=""):
    try:
        return st.secrets.get(key, default)
    except Exception:
        return os.getenv(key, default)


def groq_client():
    key = secret_value("GROQ_API_KEY")
    return Groq(api_key=key) if key else None


SAFETY_PROMPT = """You are MediTrack, a medicine-information assistant. Give general educational
information only. Do not diagnose, prescribe, recommend starting/stopping a medicine,
or create/change a personal dose or treatment schedule. Never calculate an individual
dose. Do not identify loose tablets by appearance. Do not claim a fact is verified unless
a trustworthy source is supplied. Explain uncertainty and encourage checking the official
package leaflet and asking a pharmacist or qualified clinician. For urgent or worrying
symptoms, advise contacting a qualified healthcare professional or local emergency service.
Keep language clear and concise."""


def chat_answer(question, lang, prior=None):
    client = groq_client()
    if not client:
        raise RuntimeError("GROQ_API_KEY is missing. Add it in Streamlit Cloud → App settings → Secrets.")
    messages = [{"role": "system", "content": SAFETY_PROMPT + f" Reply in {lang}."}]
    if prior:
        messages.extend(prior[-8:])
    messages.append({"role": "user", "content": question})
    result = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=messages,
        temperature=0.25,
        max_completion_tokens=900
    )
    return result.choices[0].message.content or "The AI service returned an empty response."


def speech_to_text(audio, lang):
    client = groq_client()
    if not client:
        raise RuntimeError("GROQ_API_KEY is missing from Streamlit Secrets.")
    mime = getattr(audio, "type", "") or "audio/wav"
    ext = "webm" if "webm" in mime else "mp4" if "mp4" in mime else "wav"
    result = client.audio.transcriptions.create(file=(f"question.{ext}", audio.getvalue()),
        model=WHISPER_MODEL, response_format="json", language="ur" if lang == "Urdu" else "en")
    return result.text


def vision_analyze(image, task):
    """Analyse visible package/leaflet content; never authenticate or identify loose tablets."""
    client = groq_client()
    if not client:
        raise RuntimeError("GROQ_API_KEY is missing. Add it in Streamlit Secrets.")
    mime = getattr(image, "type", "") or "image/jpeg"
    if mime not in {"image/jpeg", "image/png", "image/webp", "image/gif"}:
        raise ValueError("Please upload a JPG, PNG, or WEBP image.")
    encoded = base64.b64encode(image.getvalue()).decode("utf-8")
    result = client.chat.completions.create(
        model=VISION_MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are MediTrack's visual document assistant. Only report information that is "
                    "actually visible. Mark uncertain text as [unclear] and do not guess. Never "
                    "identify loose tablets from appearance, authenticate a product, decide if a "
                    "medicine is suitable, recommend starting/stopping a medicine, or give dosage "
                    "instructions. State that all extracted information is unverified and must be "
                    "checked against the physical package and official leaflet."
                )
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": task},
                    {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}}
                ]
            }
        ],
        temperature=0.1,
        max_completion_tokens=900
    )
    answer = result.choices[0].message.content or "No readable information was returned. Try a clearer image."
    return answer.strip()


def read_leaflet_pdf(uploaded_file):
    """Extract selectable text from a PDF leaflet; scanned PDFs need page images."""
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise RuntimeError("PDF support is unavailable. Install pypdf from requirements.txt.") from exc
    reader = PdfReader(io.BytesIO(uploaded_file.getvalue()))
    if reader.is_encrypted:
        raise ValueError("This PDF is password-protected. Upload an unlocked copy.")
    pages = []
    for index, page in enumerate(reader.pages[:20], start=1):
        page_text = (page.extract_text() or "").strip()
        if page_text:
            pages.append(f"PAGE {index}\n{page_text}")
    text = "\n\n".join(pages)
    if not text:
        return "", "No selectable text was found. This may be a scanned PDF. Export the leaflet page as an image and upload it in the image leaflet reader."
    return text[:18000], ""


def organise_leaflet_text(raw_text):
    """Summarise leaflet text for reading, without converting it into personal advice."""
    client = groq_client()
    if not client:
        raise RuntimeError("GROQ_API_KEY is missing. Add it in Streamlit Secrets.")
    result = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": (
                "Summarise the supplied medicine leaflet text faithfully using headings: product details, "
                "stated uses, warnings/precautions, side effects listed, storage, and other important "
                "notes. Include only details present in the supplied text. If a section is absent, say "
                "'Not found in the extracted text'. Do not diagnose, recommend use, interpret suitability, "
                "or provide/alter dosage. Preserve important warnings. Mention OCR/PDF extraction may be "
                "incomplete and the official leaflet and pharmacist remain authoritative."
            )},
            {"role": "user", "content": raw_text[:18000]}
        ],
        temperature=0.1,
        max_completion_tokens=1200
    )
    return (result.choices[0].message.content or "The leaflet summary could not be generated.").strip()


def speak(text, lang):
    code = "ur" if lang == "Urdu" else "en"
    audio = io.BytesIO()
    gTTS(text=text[:3500], lang=code, slow=False).write_to_fp(audio)
    return audio.getvalue()


def occurrences(reminder, start_day=None, end_day=None):
    """Return scheduled occurrences for a reminder over a bounded date window."""
    rid, mid, title, start_text, time_text, repeat, completed, medname = reminder
    start = date.fromisoformat(start_text)
    first = start_day or max(start, date.today() - timedelta(days=30))
    last = end_day or (date.today() + timedelta(days=7))
    day = max(start, first)
    out = []
    while day <= last:
        include = (repeat == "Daily" or (repeat == "Weekly" and day.weekday() == start.weekday()) or
                   (repeat == "Once" and day == start))
        if include:
            scheduled = f"{day.isoformat()} {time_text}"
            out.append((reminder, scheduled))
        if repeat == "Once" and day >= start:
            break
        day += timedelta(days=1)
    return out


# --------------------------- SESSION STATE ---------------------------
for key, default in {"messages": [], "last_answer": "", "voice_text": "", "package_result": "",
                     "package_visual_result": "", "leaflet_result": "", "report_ready": False, "last_audio": None}.items():
    if key not in st.session_state:
        st.session_state[key] = default

# --------------------------- SIDEBAR ---------------------------
with st.sidebar:
    st.markdown("""
    <div style="padding:12px 5px 22px 5px;">
      <div style="font-size:29px;font-weight:800;letter-spacing:-.8px;color:#F4F8FC;">
        <span style="color:#70E0D5;">✚</span> MediTrack
      </div>
      <div style="font-size:11px;color:#B9C8D8;letter-spacing:1.6px;margin-top:4px;">
        SMART MEDICINE MANAGEMENT
      </div>
    </div>
    <div style="font-size:11px;color:#9FB4C8;font-weight:800;letter-spacing:1.4px;margin:8px 0;">
      WORKSPACE
    </div>
    """, unsafe_allow_html=True)
    page = st.radio("MENU", ["Dashboard", "My Medicines", "Reminders", "Intake History",
        "AI Assistant", "Package Reader", "Medicine Reports", "Activity History", "Settings & About"])
    st.markdown("---")
    st.markdown("""
    <div style="background:rgba(255,255,255,.09);padding:14px;border-radius:13px;">
      <div style="font-size:12px;font-weight:800;color:#A9F0E8;">YOUR HEALTH, ORGANIZED</div>
      <div style="font-size:11px;color:#D0DCE7;line-height:1.5;margin-top:6px;">
        Keep medicine details, reminders and intake history organized in one place.
      </div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown('<div style="margin-top:12px;"><span class="pill">AI chat</span> <span class="pill">Voice</span> <span class="pill">Package reader</span></div>', unsafe_allow_html=True)
    st.caption("Single-user educational demo")

st.markdown("""
<div class="hero"><div class="kicker">Your personal medicine organiser</div>
<div class="hero-title">MediTrack</div>
<div class="hero-sub">A simple, AI-assisted space to organise your medicine list, review reminders and understand package information.</div></div>
""", unsafe_allow_html=True)
meds = medicines_all()
reminders = reminders_all()
today = date.today()

# --------------------------- DASHBOARD ---------------------------
if page == "Dashboard":
    st.subheader("Your overview")
    todays = []
    for rem in reminders:
        todays.extend([(rem, when) for r, when in occurrences(rem, today, today)])
    pending = [x for x in todays if not event_for(x[0][0], x[1]) and datetime.strptime(x[1], "%Y-%m-%d %H:%M") >= datetime.now()]
    expired = [m for m in meds if m[8] and m[8] < today.isoformat()]
    expiring = [m for m in meds if m[8] and today.isoformat() <= m[8] <= (today + timedelta(days=30)).isoformat()]
    low = [m for m in meds if m[6] <= m[7] and m[7] > 0]
    cols = st.columns(4)
    for col, label, value, note in [(cols[0], "Medicines", len(meds), "Saved entries"),
        (cols[1], "Today's doses", len(todays), "Scheduled today"), (cols[2], "Pending doses", len(pending), "Not yet recorded"),
        (cols[3], "Medicine alerts", len(expired)+len(expiring)+len(low), "Stock or expiry")]:
        with col:
            st.markdown(f'<div class="metric"><div class="metric-label">{label}</div><div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>', unsafe_allow_html=True)
    left, right = st.columns([1.2, 1])
    with left:
        st.markdown("### Today's schedule")
        if not todays: st.info("No doses scheduled for today. Add a reminder to begin.")
        for rem, scheduled in todays:
            status = event_for(rem[0], scheduled)
            st.write(f"**{scheduled[-5:]} — {rem[7] or rem[2]}**")
            st.caption(status[0] if status else ("Upcoming" if datetime.strptime(scheduled, "%Y-%m-%d %H:%M") >= datetime.now() else "Past reminder — check Intake History"))
    with right:
        st.markdown("### Medicine alerts")
        for m in expired: st.error(f"{m[1]} — expiry date passed ({m[8]}). Do not use; ask a pharmacist about safe disposal.")
        for m in expiring: st.warning(f"{m[1]} — expiry date: {m[8]}")
        for m in low: st.info(f"{m[1]} — quantity {m[6]} (low-stock threshold {m[7]})")
        if not (expired or expiring or low): st.success("No stock or expiry alerts based on the details entered.")
    st.caption("In-app reminders appear while MediTrack is open. This app does not send background phone notifications or SMS.")

# --------------------------- MEDICINES ---------------------------
elif page == "My Medicines":
    st.subheader("Medicine inventory")
    st.caption("Enter details exactly as printed on the package or provided by your healthcare professional.")
    mode = st.radio("Action", ["Add a medicine", "Edit an existing medicine"], horizontal=True)
    selected = None
    if mode == "Edit an existing medicine":
        if not meds:
            st.info("Add a medicine first.")
        else:
            labels = {f"{m[1]} — {m[3] or 'strength not entered'} (ID {m[0]})": m[0] for m in meds}
            choice = st.selectbox("Choose medicine to edit", list(labels))
            selected = medicine_by_id(labels[choice])
    if mode == "Add a medicine" or selected:
        m = selected
        with st.form("medicine_form_" + (str(m[0]) if m else "new"), clear_on_submit=(m is None)):
            c1, c2 = st.columns(2)
            name = c1.text_input("Medicine / product name *", value=m[1] if m else "")
            ingredient = c2.text_input("Active ingredient (if known)", value=m[2] if m else "")
            strength = c1.text_input("Strength as printed", value=m[3] if m else "")
            form = c2.selectbox("Dosage form", ["Not specified","Tablet","Capsule","Syrup","Drops","Cream / ointment","Injection","Inhaler","Other"], index=(["Not specified","Tablet","Capsule","Syrup","Drops","Cream / ointment","Injection","Inhaler","Other"].index(m[4]) if m and m[4] in ["Not specified","Tablet","Capsule","Syrup","Drops","Cream / ointment","Injection","Inhaler","Other"] else 0))
            barcode = c1.text_input("Barcode (optional)", value=m[5] if m else "")
            quantity = c2.number_input("Quantity recorded", min_value=0, max_value=100000, value=int(m[6]) if m else 0)
            low_stock = c1.number_input("Low-stock threshold", min_value=0, max_value=100000, value=int(m[7]) if m else 5)
            expiry_default = date.fromisoformat(m[8]) if m and m[8] else None
            expiry = c2.date_input("Expiry date (optional)", value=expiry_default)
            schedule = st.text_input("Schedule note (optional)", value=m[9] if m else "", placeholder="Use the schedule prescribed by your healthcare professional")
            notes = st.text_area("Notes (optional)", value=m[10] if m else "")
            package = st.file_uploader("Medicine package picture (optional)", type=["png","jpg","jpeg","webp"], key="medicine_image_" + (str(m[0]) if m else "new"))
            if m and m[11]: st.image(m[11], caption="Currently saved package picture", width=180)
            save = st.form_submit_button("Update medicine" if m else "Save medicine", use_container_width=True)
            if save:
                if not name.strip(): st.error("Enter the medicine name.")
                elif len(name.strip()) > 100 or len(ingredient) > 120: st.error("Please shorten the medicine name or ingredient.")
                else:
                    img = package.getvalue() if package else (m[11] if m else None)
                    data = (name.strip(), ingredient.strip(), strength.strip(), form, barcode.strip(), int(quantity), int(low_stock),
                        expiry.isoformat() if expiry else "", schedule.strip(), notes.strip(), img)
                    save_medicine(data, m[0] if m else None)
                    st.success("Medicine updated." if m else "Medicine saved.")
                    st.rerun()
    st.markdown("---")
    st.markdown("### Saved medicines")
    if not meds: st.info("Your medicine list is empty.")
    for m in meds:
        with st.container(border=True):
            a, b = st.columns([1, 4])
            with a:
                if m[11]: st.image(m[11], use_container_width=True)
                else: st.markdown("<div style='font-size:38px;text-align:center'>💊</div>", unsafe_allow_html=True)
            with b:
                st.markdown(f"**{m[1]}**")
                st.caption(" · ".join(v for v in [m[2], m[3], m[4]] if v) or "No additional details")
                st.write(f"Quantity: **{m[6]}** · Low-stock threshold: {m[7]} · Expiry: {m[8] or 'Not entered'}")
                if m[9]: st.caption(f"Schedule note: {m[9]}")
                if m[10]: st.write(m[10])
                if st.button("Delete medicine", key=f"delmed{m[0]}"):
                    remove_medicine(m[0], m[1]); st.rerun()

# --------------------------- REMINDERS ---------------------------
elif page == "Reminders":
    st.subheader("Reminder planner")
    st.caption("Enter the schedule provided by your healthcare professional. MediTrack does not choose doses or schedules.")
    meds = medicines_all()
    opts = {"General reminder (not linked)": None}
    opts.update({f"{m[1]} (ID {m[0]})": m[0] for m in meds})
    with st.form("reminder_form", clear_on_submit=True):
        selected_label = st.selectbox("Link to medicine", list(opts))
        title = st.text_input("Reminder title", placeholder="Example: Scheduled medicine")
        c1, c2 = st.columns(2)
        rd = c1.date_input("Start date", value=date.today())
        rt = c2.time_input("Reminder time", value=time(9, 0))
        repeat = st.selectbox("Repeat", ["Once", "Daily", "Weekly"])
        ok = st.form_submit_button("Create reminder", use_container_width=True)
        if ok:
            if not title.strip(): st.error("Enter a reminder title.")
            elif rd < date.today(): st.error("Choose today or a future start date.")
            else:
                add_reminder(opts[selected_label], title.strip(), rd, rt, repeat)
                st.success("Reminder saved."); st.rerun()
    st.markdown("---")
    st.markdown("### Upcoming and due reminders")
    now = datetime.now()
    upcoming = []
    for rem in reminders_all():
        upcoming.extend(occurrences(rem, date.today(), date.today()+timedelta(days=7)))
    upcoming.sort(key=lambda x: x[1])
    if not upcoming: st.info("No reminders scheduled for the next seven days.")
    for rem, scheduled in upcoming:
        dt = datetime.strptime(scheduled, "%Y-%m-%d %H:%M")
        event = event_for(rem[0], scheduled)
        if not event and dt < now:
            status = "Missed"
        else:
            status = event[0] if event else ("Due" if dt.date() == date.today() else "Upcoming")
        with st.container(border=True):
            st.markdown(f"**{rem[7] or rem[2]} — {scheduled}**")
            st.caption(f"{rem[5]} · {status}")
            if not event and dt <= now:
                c1, c2 = st.columns(2)
                if c1.button("Mark taken", key=f"taken_{rem[0]}_{scheduled}"):
                    record_dose(rem, scheduled, "Taken"); st.rerun()
                if c2.button("Mark skipped", key=f"skip_{rem[0]}_{scheduled}"):
                    record_dose(rem, scheduled, "Skipped"); st.rerun()
            if rem[5] == "Once" and st.button("Delete reminder", key=f"delrem{rem[0]}"):
                delete_reminder(rem[0]); st.rerun()
    st.caption("Missed is calculated when a scheduled time has passed without a recorded intake. It is not a medical judgement.")

# --------------------------- INTAKE HISTORY ---------------------------
elif page == "Intake History":
    st.subheader("Medicine intake history")
    st.caption("Your records show what you marked as taken or skipped. Past unrecorded doses are displayed as missed.")
    rows = dose_history()
    # Add derived missed events from recent past occurrences without pretending they were recorded.
    derived = []
    now = datetime.now()
    for rem in reminders_all():
        for _, scheduled in occurrences(rem, date.today()-timedelta(days=30), date.today()):
            dt = datetime.strptime(scheduled, "%Y-%m-%d %H:%M")
            if dt < now and not event_for(rem[0], scheduled):
                derived.append((rem[7] or rem[2], scheduled, "Missed", "Automatically identified from an unrecorded past reminder"))
    all_rows = [(a,b,c,d) for a,b,c,d in rows] + derived
    all_rows.sort(key=lambda x: x[1], reverse=True)
    if not all_rows: st.info("No intake history yet. Mark a scheduled dose as taken or skipped in Reminders.")
    else:
        st.metric("Recorded / identified dose events", len(all_rows))
        for name, scheduled, status, recorded in all_rows:
            with st.container(border=True):
                c1,c2 = st.columns([3,1])
                c1.markdown(f"**{name}**")
                c1.caption(f"Scheduled: {scheduled} · Recorded: {recorded}")
                c2.markdown(f"**{status}**")
        csv_buffer = io.StringIO()
        writer = csv.writer(csv_buffer)
        writer.writerow(["Medicine", "Scheduled for", "Status", "Recorded at"])
        writer.writerows(all_rows)
        st.download_button("Download intake history (CSV)", data=csv_buffer.getvalue(), file_name="meditrack_intake_history.csv", mime="text/csv")

# --------------------------- AI ASSISTANT ---------------------------
elif page == "AI Assistant":
    st.subheader("AI medicine-information assistant")
    st.caption("General educational information only. AI responses can be incorrect or incomplete.")
    language_choice = st.radio(
        "Choose your language / اپنی زبان منتخب کریں",
        ["English", "اردو — Urdu"],
        horizontal=True,
        key="ai_voice_language_choice",
    )
    lang = "Urdu" if language_choice.startswith("اردو") else "English"
    if lang == "Urdu":
        st.info("زبان: اردو — آپ کا سوال، AI کا جواب، اور آواز اردو میں ہوں گے۔")
    else:
        st.info("Language: English — your question, AI reply, and spoken audio will use English.")
    st.caption(f"AI provider: Groq · Speech recognition: Whisper · Voice output: Google Text-to-Speech")
    auto_speak = st.checkbox("Automatically read each new AI answer aloud", value=False, key="auto_speak_answers")
    st.info("Do not use AI for diagnosis, personal dosage, or treatment decisions. Verify medicine information with a pharmacist or clinician.")
    with st.expander("🎙️ Ask using your voice"):
        recording = st.audio_input("Record a short question")
        if recording and st.button("Transcribe voice with Whisper"):
            try:
                with st.spinner("Converting speech to text..."):
                    st.session_state.voice_text = speech_to_text(recording, lang)
            except Exception as e: st.error(f"Speech recognition failed: {e}")
        if st.session_state.voice_text:
            st.text_area("Recognised words — review before sending", key="voice_text")
    question = st.text_area("Your question", placeholder="Ask a general medicine-information question...", height=100)
    if st.button("Ask MediTrack", type="primary", use_container_width=True):
        q = question.strip() or st.session_state.voice_text.strip()
        if not q: st.warning("Type or record a question first.")
        elif len(q) > 1800: st.warning("Please keep the question under 1,800 characters.")
        else:
            try:
                with st.spinner("Asking MediTrack AI..."):
                    answer = chat_answer(q, lang, st.session_state.messages)
                st.session_state.messages.extend([{"role":"user","content":q},{"role":"assistant","content":answer}])
                st.session_state.last_answer = answer
                if auto_speak:
                    with st.spinner("Preparing spoken answer..."):
                        st.session_state.last_audio = speak(answer, lang)
                log_event("AI question", f"Groq ({lang}): {q[:160]}")
            except Exception as e: st.error(f"AI request failed: {e}")
    if st.session_state.messages:
        st.markdown("### Conversation")
        for msg in st.session_state.messages[-12:]:
            with st.chat_message(msg["role"]): st.markdown(msg["content"])
    if st.session_state.last_answer:
        if st.button("🔊 Generate spoken answer", use_container_width=True):
            try:
                with st.spinner(f"Creating {lang} audio..."):
                    st.session_state.last_audio = speak(st.session_state.last_answer, lang)
            except Exception as e:
                st.error(f"Text-to-speech is unavailable: {e}")
        if st.session_state.get("last_audio"):
            st.audio(st.session_state.last_audio, format="audio/mp3")
    if st.button("Clear conversation"):
        st.session_state.messages = []; st.session_state.last_answer = ""; st.session_state.voice_text = ""; st.session_state.last_audio = None; st.rerun()

# --------------------------- PACKAGE READER ---------------------------
elif page == "Package Reader":
    st.subheader("AI package and leaflet reader")
    st.caption("Analyse package appearance, transcribe visible text, or organise leaflet content.")
    st.warning("These tools do not verify medicine identity or authenticity, identify loose tablets, or decide whether a medicine is suitable. Always verify results with the physical packaging, official leaflet, and a pharmacist.")

    visual_tab, text_tab, leaflet_tab = st.tabs([
        "📦 Package recognition", "🔎 Text recognition", "📄 Leaflet recognition"
    ])

    with visual_tab:
        st.markdown("### Package image analysis")
        st.caption("Describes visible packaging features such as box/bottle type, colours, layout, and readable label areas. It does not identify the medicine.")
        package_visual = st.file_uploader("Upload medicine package image", type=["png", "jpg", "jpeg", "webp"], key="package_visual_upload")
        if package_visual:
            st.image(package_visual, caption="Uploaded package image", use_container_width=True)
            if st.button("Analyse package appearance", key="analyse_package_visual", type="primary"):
                if len(package_visual.getvalue()) > 8 * 1024 * 1024:
                    st.error("Please upload an image smaller than 8 MB.")
                else:
                    try:
                        with st.spinner("Analysing visible package features..."):
                            result = vision_analyze(package_visual, "Describe only the visible physical packaging: whether it appears to be a box, bottle, tube, blister outer carton or another package; visible colours, layout, symbols, and clearly readable headings. Do not name or identify the medicine. Clearly separate observations from unclear details.")
                        st.session_state.package_visual_result = result
                        log_event("Package appearance analysed", package_visual.name)
                    except Exception as e:
                        st.error(f"Image analysis failed: {e}")
        if st.session_state.get("package_visual_result"):
            st.markdown("#### Recognition result")
            st.write(st.session_state.package_visual_result)

    with text_tab:
        st.markdown("### Printed text extraction")
        st.caption("Reads visible text from a medicine box, bottle label, or outer carton.")
        package_text_image = st.file_uploader("Upload a sharp, well-lit label photo", type=["png", "jpg", "jpeg", "webp"], key="package_text_upload")
        if package_text_image:
            st.image(package_text_image, caption="Label photo", use_container_width=True)
            if st.button("Extract visible text", key="extract_package_text", type="primary"):
                if len(package_text_image.getvalue()) > 8 * 1024 * 1024:
                    st.error("Please upload an image smaller than 8 MB.")
                else:
                    try:
                        with st.spinner("Reading visible label text..."):
                            result = vision_analyze(package_text_image, "Transcribe all clearly visible printed text. Organise it under visible headings such as product name, active ingredient, strength, dosage form, manufacturer, batch/lot, manufacturing date and expiry date only where actually readable. Do not infer missing fields. Mark uncertain text [unclear].")
                        st.session_state.package_result = result
                        log_event("Package text extracted", package_text_image.name)
                    except Exception as e:
                        st.error(f"Text extraction failed: {e}")
        if st.session_state.get("package_result"):
            st.markdown("#### Extracted text")
            st.write(st.session_state.package_result)

    with leaflet_tab:
        st.markdown("### Medicine leaflet reader")
        st.caption("Upload a text-based PDF leaflet or a clear photo/screenshot of a leaflet page.")
        leaflet_file = st.file_uploader("Upload leaflet PDF or image", type=["pdf", "png", "jpg", "jpeg", "webp"], key="leaflet_upload")
        if leaflet_file:
            if leaflet_file.type == "application/pdf" or leaflet_file.name.lower().endswith(".pdf"):
                if st.button("Read and organise PDF leaflet", key="read_leaflet_pdf", type="primary"):
                    if len(leaflet_file.getvalue()) > 12 * 1024 * 1024:
                        st.error("Please upload a PDF smaller than 12 MB.")
                    else:
                        try:
                            with st.spinner("Extracting leaflet text..."):
                                raw_text, note = read_leaflet_pdf(leaflet_file)
                            if note:
                                st.warning(note)
                            else:
                                with st.spinner("Organising leaflet information..."):
                                    summary = organise_leaflet_text(raw_text)
                                st.session_state.leaflet_result = summary
                                log_event("Leaflet PDF read", leaflet_file.name)
                        except Exception as e:
                            st.error(f"Leaflet reading failed: {e}")
            else:
                st.image(leaflet_file, caption="Uploaded leaflet page", use_container_width=True)
                if st.button("Read leaflet page image", key="read_leaflet_image", type="primary"):
                    if len(leaflet_file.getvalue()) > 8 * 1024 * 1024:
                        st.error("Please upload an image smaller than 8 MB.")
                    else:
                        try:
                            with st.spinner("Reading leaflet page..."):
                                result = vision_analyze(leaflet_file, "Transcribe and organise the visible leaflet text under headings such as product information, stated uses, warnings, precautions, side effects, storage, and other instructions. Include only text that is visible. Mark unclear parts [unclear]. Do not interpret the text as personal medical advice or add dosage guidance.")
                            st.session_state.leaflet_result = result
                            log_event("Leaflet image read", leaflet_file.name)
                        except Exception as e:
                            st.error(f"Leaflet image reading failed: {e}")
        if st.session_state.get("leaflet_result"):
            st.markdown("#### Leaflet reading result")
            st.write(st.session_state.leaflet_result)
            st.download_button("Download leaflet notes", data=st.session_state.leaflet_result, file_name="meditrack_leaflet_notes.txt", mime="text/plain")

# --------------------------- MEDICINE REPORTS ---------------------------
elif page == "Medicine Reports":
    st.subheader("Medicine inventory report")
    st.caption("A summary of information you entered into MediTrack. This is an organisation report, not medical advice.")
    report_meds = medicines_all()
    if not report_meds:
        st.info("No medicines have been saved yet. Add an entry in My Medicines to build your report.")
    else:
        today_report = date.today()
        expired_items = [m for m in report_meds if m[8] and m[8] < today_report.isoformat()]
        expiring_items = [m for m in report_meds if m[8] and today_report.isoformat() <= m[8] <= (today_report + timedelta(days=30)).isoformat()]
        low_items = [m for m in report_meds if m[7] > 0 and m[6] <= m[7]]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Saved medicines", len(report_meds))
        c2.metric("Low stock", len(low_items))
        c3.metric("Expiry passed", len(expired_items))
        c4.metric("Expiring in 30 days", len(expiring_items))

        st.markdown("### Inventory details")
        report_rows = []
        for m in report_meds:
            report_rows.append({
                "Medicine": m[1],
                "Ingredient": m[2] or "",
                "Strength": m[3] or "",
                "Form": m[4] or "",
                "Quantity recorded": m[6],
                "Low-stock threshold": m[7],
                "Expiry date": m[8] or "Not entered",
                "Schedule note": m[9] or ""
            })
        st.dataframe(report_rows, use_container_width=True, hide_index=True)

        if expired_items:
            st.error("Expiry dates have passed for: " + ", ".join(m[1] for m in expired_items))
        if expiring_items:
            st.warning("Expiry dates within 30 days: " + ", ".join(m[1] for m in expiring_items))
        if low_items:
            st.info("Below the recorded stock threshold: " + ", ".join(m[1] for m in low_items))

        csv_buffer = io.StringIO()
        writer = csv.DictWriter(csv_buffer, fieldnames=list(report_rows[0].keys()))
        writer.writeheader()
        writer.writerows(report_rows)
        st.download_button(
            "Download medicine inventory report (CSV)",
            data=csv_buffer.getvalue(),
            file_name="meditrack_inventory_report.csv",
            mime="text/csv",
            use_container_width=True
        )
        st.caption("Check all details against the actual package. Do not use this report to make treatment or dosage decisions.")

# --------------------------- ACTIVITY HISTORY ---------------------------
elif page == "Activity History":
    st.subheader("Application activity")
    history = activity_all()
    if not history: st.info("No activity recorded yet.")
    for category, details, created in history:
        with st.container(border=True):
            st.markdown(f"**{category}**"); st.write(details); st.caption(created)

# --------------------------- SETTINGS ---------------------------
elif page == "Settings & About":
    st.subheader("Settings and project information")
    st.markdown("### AI configuration")
    st.write(f"Groq chat model: `{CHAT_MODEL}`")
    st.write(f"Groq vision model: `{VISION_MODEL}`")
    st.write(f"Groq speech recognition: `{WHISPER_MODEL}`")
    st.write("Text-to-speech: gTTS")
    if st.button("Test Groq API connection"):
        try:
            client = groq_client()
            if not client:
                st.error("GROQ_API_KEY is missing. Add it in Streamlit Secrets.")
            else:
                client.models.list()
                st.success("Groq API connection succeeded.")
        except Exception as e:
            st.error(f"Groq connection test failed: {e}")
    st.markdown("### Required API secret")
    st.code('GROQ_API_KEY = "your_groq_key"\\n# Optional vision model override:\\nGROQ_VISION_MODEL = "meta-llama/llama-4-scout-17b-16e-instruct"', language="toml")
    st.caption("Add this value in Streamlit Cloud → App settings → Secrets. Never commit real API keys to GitHub.")
    st.markdown("### Data and privacy")
    st.write("This single-user demonstration stores data in a local SQLite file. Streamlit Cloud local files may not be permanent and a public app may be accessible to other visitors. Do not enter real or sensitive patient records. For a real patient service, a secure managed database and access controls would be required.")
    st.markdown("### Limitations")
    st.markdown("- AI output can be inaccurate; verify information with a qualified pharmacist or clinician.\n- No diagnosis, prescribing, personal dose calculations or treatment changes.\n- Package recognition describes visible packaging, text recognition transcribes visible print, and leaflet recognition extracts or organises leaflet text; none authenticates a product.\n- Reminders appear inside the app; no background push notifications or SMS are sent.\n- Missed doses are inferred from past reminders without a taken/skipped record.")
    st.markdown("### Technology")
    st.write("Python · Streamlit · Groq API (chat, vision and Whisper voice transcription) · gTTS · SQLite · GitHub · Streamlit Community Cloud")

st.markdown("---")
st.caption("MediTrack · Educational medicine-management demonstration · Always verify medicine information with a qualified healthcare professional.")
