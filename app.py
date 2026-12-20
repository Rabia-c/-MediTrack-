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
from huggingface_hub import InferenceClient

# ============================================================
# MediTrack — single-user educational medicine-management demo
# ============================================================
st.set_page_config(page_title="MediTrack", page_icon="✚", layout="wide")

DB_PATH = Path("meditrack.db")
CHAT_MODEL = "openai/gpt-oss-120b"
VISION_MODEL = "meta-llama/llama-4-scout-17b-16e-instruct"
WHISPER_MODEL = "whisper-large-v3"
HF_MODEL_DEFAULT = "Qwen/Qwen2.5-7B-Instruct"

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
:root { --navy:#10243a; --teal:#0d9488; --ink:#172b43; --muted:#64748b; }
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
h1,h2,h3 { font-family:'Manrope',sans-serif; color:var(--ink); }
.stApp { background:linear-gradient(135deg,#f4f8fc 0%,#edf5f7 100%); }
section[data-testid="stSidebar"] { background:linear-gradient(180deg,#10243a,#183c55); }
section[data-testid="stSidebar"] * { color:#f4f8fb !important; }
div[data-testid="stMetric"] { background:white; border:1px solid #e2eaf0; padding:16px; border-radius:16px; }
div[data-testid="stForm"], div[data-testid="stExpander"] { border-radius:16px; }
.stButton>button, .stDownloadButton>button { border-radius:10px; border:0; background:#0d9488; color:white; font-weight:600; }
.stButton>button:hover, .stDownloadButton>button:hover { background:#0b766e; color:white; }
div[data-testid="stVerticalBlockBorderWrapper"] { border-radius:16px; }
.hero { padding:25px 28px; border-radius:20px; color:white; background:linear-gradient(115deg,#10243a,#087f8c); margin-bottom:18px; }
.hero h1 { color:white; margin:0; font-size:2rem; }
.hero p { color:#d9f2f3; margin:.35rem 0 0 0; }
.small-muted { color:#64748b; font-size:.88rem; }
</style>
""", unsafe_allow_html=True)


# --------------------------- Database ---------------------------
def db():
    con = sqlite3.connect(DB_PATH, check_same_thread=False)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys=ON")
    return con


def init_db():
    with db() as con:
        con.executescript("""
        CREATE TABLE IF NOT EXISTS medicines(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL, strength TEXT DEFAULT '', form TEXT DEFAULT '',
            instructions TEXT DEFAULT '', stock INTEGER DEFAULT 0,
            expiry TEXT DEFAULT '', image BLOB, created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS reminders(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            medicine_id INTEGER NOT NULL,
            reminder_time TEXT NOT NULL,
            frequency TEXT NOT NULL,
            start_date TEXT NOT NULL,
            end_date TEXT DEFAULT '',
            active INTEGER DEFAULT 1,
            FOREIGN KEY(medicine_id) REFERENCES medicines(id) ON DELETE CASCADE
        );
        CREATE TABLE IF NOT EXISTS dose_events(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            medicine_id INTEGER,
            reminder_id INTEGER,
            scheduled_for TEXT NOT NULL,
            status TEXT NOT NULL,
            recorded_at TEXT NOT NULL,
            FOREIGN KEY(medicine_id) REFERENCES medicines(id) ON DELETE SET NULL,
            FOREIGN KEY(reminder_id) REFERENCES reminders(id) ON DELETE SET NULL
        );
        CREATE TABLE IF NOT EXISTS activity(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            action TEXT NOT NULL, detail TEXT DEFAULT '',
            created_at TEXT NOT NULL
        );
        """)
        con.commit()


def log_event(action, detail=""):
    with db() as con:
        con.execute("INSERT INTO activity(action,detail,created_at) VALUES(?,?,?)",
                    (action, detail, datetime.now().isoformat(timespec="seconds")))


def medicines_all():
    with db() as con:
        return con.execute("SELECT * FROM medicines ORDER BY lower(name)").fetchall()


def medicine_by_id(mid):
    with db() as con:
        return con.execute("SELECT * FROM medicines WHERE id=?", (mid,)).fetchone()


def save_medicine(mid, name, strength, form, instructions, stock, expiry, image):
    with db() as con:
        if mid:
            if image is None:
                con.execute("""UPDATE medicines SET name=?,strength=?,form=?,instructions=?,stock=?,expiry=? WHERE id=?""",
                            (name, strength, form, instructions, stock, expiry, mid))
            else:
                con.execute("""UPDATE medicines SET name=?,strength=?,form=?,instructions=?,stock=?,expiry=?,image=? WHERE id=?""",
                            (name, strength, form, instructions, stock, expiry, image, mid))
            log_event("Updated medicine", name)
        else:
            con.execute("""INSERT INTO medicines(name,strength,form,instructions,stock,expiry,image,created_at)
                           VALUES(?,?,?,?,?,?,?,?)""",
                        (name, strength, form, instructions, stock, expiry, image,
                         datetime.now().isoformat(timespec="seconds")))
            log_event("Added medicine", name)
        con.commit()


def remove_medicine(mid):
    med = medicine_by_id(mid)
    if med:
        with db() as con:
            con.execute("DELETE FROM medicines WHERE id=?", (mid,))
            con.commit()
        log_event("Deleted medicine", med["name"])


def reminders_all(active_only=False):
    with db() as con:
        q = """SELECT r.*,m.name,m.strength FROM reminders r
               JOIN medicines m ON m.id=r.medicine_id"""
        if active_only:
            q += " WHERE r.active=1"
        return con.execute(q + " ORDER BY r.reminder_time").fetchall()


def add_reminder(mid, reminder_time, frequency, start_date, end_date):
    with db() as con:
        con.execute("""INSERT INTO reminders(medicine_id,reminder_time,frequency,start_date,end_date)
                       VALUES(?,?,?,?,?)""",
                    (mid, reminder_time, frequency, start_date, end_date))
        con.commit()
    log_event("Created reminder", f"Medicine ID {mid}, {frequency} at {reminder_time}")


def delete_reminder(rid):
    with db() as con:
        con.execute("UPDATE reminders SET active=0 WHERE id=?", (rid,))
        con.commit()
    log_event("Deactivated reminder", f"Reminder #{rid}")


def occurrences(reminder, from_date=None, to_date=None):
    start = date.fromisoformat(reminder["start_date"])
    end = date.fromisoformat(reminder["end_date"]) if reminder["end_date"] else date.today() + timedelta(days=30)
    start = max(start, from_date or date.today() - timedelta(days=30))
    end = min(end, to_date or date.today() + timedelta(days=7))
    if end < start:
        return []
    result, d = [], start
    while d <= end:
        if reminder["frequency"] == "Once":
            valid = d == date.fromisoformat(reminder["start_date"])
        elif reminder["frequency"] == "Weekly":
            valid = d.weekday() == date.fromisoformat(reminder["start_date"]).weekday()
        else:
            valid = True
        if valid:
            result.append(datetime.combine(d, time.fromisoformat(reminder["reminder_time"])))
        d += timedelta(days=1)
    return result


def record_dose(mid, rid, scheduled, status):
    with db() as con:
        con.execute("""INSERT INTO dose_events(medicine_id,reminder_id,scheduled_for,status,recorded_at)
                       VALUES(?,?,?,?,?)""",
                    (mid, rid, scheduled, status, datetime.now().isoformat(timespec="seconds")))
        con.commit()
    log_event(f"Dose marked {status.lower()}", f"Medicine ID {mid}")


def dose_history():
    with db() as con:
        return con.execute("""SELECT d.*,m.name FROM dose_events d
                              LEFT JOIN medicines m ON m.id=d.medicine_id
                              ORDER BY d.scheduled_for DESC LIMIT 500""").fetchall()


def activity_all():
    with db() as con:
        return con.execute("SELECT * FROM activity ORDER BY id DESC LIMIT 200").fetchall()


# --------------------------- API clients ---------------------------
def secret_value(key):
    try:
        return st.secrets.get(key, os.getenv(key, ""))
    except Exception:
        return os.getenv(key, "")


def groq_client():
    key = secret_value("GROQ_API_KEY")
    return Groq(api_key=key) if key else None


def hf_client():
    token = secret_value("HF_TOKEN")
    return InferenceClient(token=token) if token else None


SAFETY_PROMPT = """You are MediTrack's educational medicine-information assistant.
Give general, easy-to-understand information only. Do not diagnose, prescribe,
recommend starting/stopping medicines, or calculate/change a person's dose.
Do not claim that an image or barcode authenticates a medicine. Encourage users
to confirm medicine decisions with a qualified pharmacist or clinician.
If a question describes an urgent medical emergency, advise seeking emergency
medical help immediately. Do not invent product-specific facts."""


def chat_answer(question, lang="English", provider="Groq", prior=None):
    language_instruction = (
        "Reply only in natural Urdu using Urdu script (اردو رسم الخط). "
        "Use short, simple sentences. Avoid Roman Urdu and unnecessary English."
        if lang == "Urdu" else "Reply in clear, simple English."
    )
    messages = [{"role": "system", "content": SAFETY_PROMPT + "\n" + language_instruction}]
    if prior:
        messages.extend(prior[-8:])
    messages.append({"role": "user", "content": question})
    if provider == "Groq":
        client = groq_client()
        if not client:
            raise RuntimeError("GROQ_API_KEY is missing. Add it in Streamlit Cloud → App settings → Secrets.")
        response = client.chat.completions.create(
            model=CHAT_MODEL, messages=messages, temperature=0.25, max_tokens=900
        )
        return response.choices[0].message.content.strip()
    client = hf_client()
    if not client:
        raise RuntimeError("HF_TOKEN is missing. Add it in Streamlit Cloud → App settings → Secrets.")
    model = secret_value("HF_CHAT_MODEL") or HF_MODEL_DEFAULT
    response = client.chat_completion(
        model=model, messages=messages, max_tokens=800, temperature=0.25
    )
    return response.choices[0].message.content.strip()


def speech_to_text(audio_bytes, lang="English"):
    client = groq_client()
    if not client:
        raise RuntimeError("GROQ_API_KEY is missing in Streamlit Secrets.")
    transcription = client.audio.transcriptions.create(
        file=("recording.wav", audio_bytes), model=WHISPER_MODEL,
        language="ur" if lang == "Urdu" else "en"
    )
    return transcription.text.strip()


def speak(text, lang="English"):
    output = io.BytesIO()
    gTTS(text=text, lang="ur" if lang == "Urdu" else "en").write_to_fp(output)
    output.seek(0)
    return output.read()


def image_question(image_bytes, mime, prompt):
    client = groq_client()
    if not client:
        raise RuntimeError("GROQ_API_KEY is missing in Streamlit Secrets.")
    encoded = base64.b64encode(image_bytes).decode("utf-8")
    data_url = f"data:{mime};base64,{encoded}"
    response = client.chat.completions.create(
        model=VISION_MODEL,
        messages=[
            {"role": "system", "content": SAFETY_PROMPT +
             " Read only clearly visible printed package text. If unclear, say so. Never identify loose pills or verify authenticity."},
            {"role": "user", "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": data_url}}
            ]}
        ],
        temperature=0.1, max_tokens=900
    )
    return response.choices[0].message.content.strip()


def barcode_lookup(code):
    digits = "".join(ch for ch in code if ch.isdigit())
    if not (10 <= len(digits) <= 11):
        raise ValueError("This lookup currently accepts a 10- or 11-digit NDC-style code, not ordinary retail EAN/UPC barcodes.")
    normalized = digits.zfill(11)
    url = "https://api.fda.gov/drug/ndc.json"
    response = requests.get(url, params={"search": f'packaging.package_ndc:"{normalized}"', "limit": 5}, timeout=15)
    if response.status_code == 404:
        return []
    response.raise_for_status()
    return response.json().get("results", [])


def medicine_report(query):
    response = requests.get(
        "https://api.fda.gov/drug/label.json",
        params={"search": f'openfda.brand_name:"{query}" OR openfda.generic_name:"{query}"', "limit": 5},
        timeout=15
    )
    if response.status_code == 404:
        return []
    response.raise_for_status()
    return response.json().get("results", [])


def schedule_items():
    items = []
    now = datetime.now()
    for reminder in reminders_all(active_only=True):
        for scheduled in occurrences(reminder, date.today(), date.today()):
            if scheduled.date() == date.today():
                items.append((scheduled, reminder))
    items.sort(key=lambda x: x[0])
    return items


# --------------------------- Session state ---------------------------
init_db()
defaults = {
    "messages": [], "last_answer": "", "voice_text": "",
    "package_result": "", "barcode_results": [], "hf_chat_model": HF_MODEL_DEFAULT
}
for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


def clear_conversation():
    st.session_state.messages = []
    st.session_state.last_answer = ""
    st.session_state.voice_text = ""


# --------------------------- Sidebar ---------------------------
st.sidebar.markdown("## ✚ MediTrack")
st.sidebar.caption("Medicine management • AI assistance")
page = st.sidebar.radio("Navigation", [
    "Dashboard", "My Medicines", "Reminders", "Intake History",
    "AI Assistant", "Package Reader", "Barcode Lookup",
    "Medicine Reports", "Activity History", "Settings & About"
])
st.sidebar.markdown("---")
st.sidebar.caption("Educational demonstration • Use fictional data")


# --------------------------- Dashboard ---------------------------
if page == "Dashboard":
    meds = medicines_all()
    today_items = schedule_items()
    history = dose_history()
    marked = {(r["reminder_id"], r["scheduled_for"]): r["status"] for r in history}
    pending = sum(1 for dt, r in today_items if (r["id"], dt.isoformat(timespec="minutes")) not in marked and dt >= datetime.now())
    expired = sum(1 for m in meds if m["expiry"] and m["expiry"] < date.today().isoformat())
    low_stock = sum(1 for m in meds if m["stock"] <= 5)
    st.markdown('<div class="hero"><h1>Welcome to MediTrack</h1><p>A simple place to organize medicine records and track reminder activity.</p></div>', unsafe_allow_html=True)
    a, b, c, d = st.columns(4)
    a.metric("Medicines", len(meds))
    b.metric("Upcoming today", pending)
    c.metric("Low stock", low_stock)
    d.metric("Expired", expired)
    st.subheader("Today's reminder schedule")
    if not today_items:
        st.info("No active reminders scheduled for today.")
    for scheduled, reminder in today_items:
        key = (reminder["id"], scheduled.isoformat(timespec="minutes"))
        status = marked.get(key)
        with st.container(border=True):
            col1, col2, col3 = st.columns([3, 1, 1])
            col1.write(f"**{scheduled.strftime('%I:%M %p')} — {reminder['name']}**")
            col1.caption(f"{reminder['strength']} · {reminder['frequency']}")
            if status:
                col2.write(f"Recorded: {status}")
            elif scheduled < datetime.now():
                col2.write("Past reminder")
            else:
                col2.write("Upcoming")
            col3.write("Manage in Reminders")
    st.caption("Reminders are displayed while the app is open; this demo does not send background notifications.")


# --------------------------- Medicines ---------------------------
elif page == "My Medicines":
    st.title("My Medicines")
    meds = medicines_all()
    with st.expander("＋ Add a medicine", expanded=not bool(meds)):
        with st.form("add_medicine_form", clear_on_submit=True):
            name = st.text_input("Medicine name *")
            strength = st.text_input("Strength (optional)", placeholder="e.g. 500 mg")
            form = st.selectbox("Dosage form", ["Tablet", "Capsule", "Syrup", "Injection", "Cream", "Drops", "Other"])
            instructions = st.text_area("Notes / label instructions", placeholder="Enter only information confirmed by your healthcare professional.")
            stock = st.number_input("Pack/stock count (optional)", min_value=0, step=1)
            expiry = st.date_input("Expiry date (optional)", value=None)
            image_file = st.file_uploader("Package photo (optional)", type=["png", "jpg", "jpeg"])
            submitted = st.form_submit_button("Save medicine")
            if submitted:
                if not name.strip():
                    st.error("Please enter a medicine name.")
                else:
                    img = image_file.getvalue() if image_file else None
                    save_medicine(None, name.strip(), strength.strip(), form, instructions.strip(),
                                  int(stock), expiry.isoformat() if expiry else "", img)
                    st.success("Medicine saved.")
                    st.rerun()
    st.subheader("Saved medicines")
    if not meds:
        st.info("No medicines added yet.")
    for med in meds:
        with st.container(border=True):
            left, right = st.columns([4, 1])
            left.markdown(f"**{med['name']}** · {med['strength'] or 'Strength not entered'}")
            left.caption(f"{med['form']} · Stock: {med['stock']} · Expiry: {med['expiry'] or 'Not entered'}")
            if med["instructions"]:
                left.write(med["instructions"])
            if med["image"]:
                left.image(med["image"], width=160)
            with right:
                if st.button("Edit", key=f"edit_{med['id']}"):
                    st.session_state[f"editing_{med['id']}"] = True
                if st.button("Delete", key=f"delete_{med['id']}"):
                    st.session_state[f"confirm_delete_{med['id']}"] = True
            if st.session_state.get(f"confirm_delete_{med['id']}"):
                st.warning("Delete this medicine and its reminders?")
                x, y = st.columns(2)
                if x.button("Confirm delete", key=f"yesdel_{med['id']}"):
                    remove_medicine(med["id"])
                    st.rerun()
                if y.button("Cancel", key=f"nodel_{med['id']}"):
                    st.session_state[f"confirm_delete_{med['id']}"] = False
            if st.session_state.get(f"editing_{med['id']}"):
                with st.form(f"edit_form_{med['id']}"):
                    ename = st.text_input("Name", med["name"])
                    estrength = st.text_input("Strength", med["strength"])
                    eform = st.selectbox("Form", ["Tablet", "Capsule", "Syrup", "Injection", "Cream", "Drops", "Other"],
                                         index=["Tablet", "Capsule", "Syrup", "Injection", "Cream", "Drops", "Other"].index(med["form"]) if med["form"] in ["Tablet", "Capsule", "Syrup", "Injection", "Cream", "Drops", "Other"] else 6)
                    einstructions = st.text_area("Notes", med["instructions"])
                    estock = st.number_input("Stock", min_value=0, value=int(med["stock"]), step=1)
                    eexpiry = st.text_input("Expiry (YYYY-MM-DD)", med["expiry"])
                    eimage = st.file_uploader("Replace package photo (optional)", type=["png", "jpg", "jpeg"], key=f"img_{med['id']}")
                    save = st.form_submit_button("Update")
                    if save:
                        try:
                            if eexpiry and len(eexpiry) == 10:
                                date.fromisoformat(eexpiry)
                            elif eexpiry:
                                raise ValueError()
                            save_medicine(med["id"], ename.strip(), estrength.strip(), eform, einstructions.strip(),
                                          int(estock), eexpiry, eimage.getvalue() if eimage else None)
                            st.session_state[f"editing_{med['id']}"] = False
                            st.success("Updated.")
                            st.rerun()
                        except ValueError:
                            st.error("Enter expiry as YYYY-MM-DD or leave it blank.")


# --------------------------- Reminders ---------------------------
elif page == "Reminders":
    st.title("Reminders")
    meds = medicines_all()
    if not meds:
        st.info("Add a medicine first, then create a reminder.")
    else:
        labels = {f"{m['name']} · {m['strength']} (ID {m['id']})": m["id"] for m in meds}
        with st.form("reminder_form"):
            selected = st.selectbox("Medicine", list(labels))
            rtime = st.time_input("Reminder time", value=time(9, 0))
            frequency = st.selectbox("Frequency", ["Once", "Daily", "Weekly"])
            start = st.date_input("Start date", value=date.today())
            end = st.date_input("End date (optional)", value=None)
            create = st.form_submit_button("Create reminder")
            if create:
                if end and end < start:
                    st.error("End date must be on or after start date.")
                else:
                    add_reminder(labels[selected], rtime.strftime("%H:%M"), frequency,
                                 start.isoformat(), end.isoformat() if end else "")
                    st.success("Reminder created.")
                    st.rerun()
    st.subheader("Active reminders")
    for r in reminders_all(active_only=True):
        with st.container(border=True):
            c1, c2 = st.columns([4, 1])
            c1.write(f"**{r['name']}** — {r['reminder_time']} · {r['frequency']}")
            c1.caption(f"Starts {r['start_date']} · Ends {r['end_date'] or 'No end date'}")
            if c2.button("Deactivate", key=f"deact_{r['id']}"):
                delete_reminder(r["id"])
                st.rerun()
    st.subheader("Record a reminder")
    all_reminders = reminders_all(active_only=True)
    if all_reminders:
        choice = st.selectbox("Select reminder", all_reminders,
                              format_func=lambda r: f"{r['name']} — {r['reminder_time']} ({r['frequency']})",
                              key="dose_reminder_select")
        event_date = st.date_input("Scheduled date", value=date.today(), key="dose_date")
        event_time = time.fromisoformat(choice["reminder_time"])
        scheduled = datetime.combine(event_date, event_time).isoformat(timespec="minutes")
        x, y = st.columns(2)
        if x.button("Mark taken", key="mark_taken"):
            record_dose(choice["medicine_id"], choice["id"], scheduled, "Taken")
            st.success("Recorded as taken.")
        if y.button("Mark skipped", key="mark_skipped"):
            record_dose(choice["medicine_id"], choice["id"], scheduled, "Skipped")
            st.success("Recorded as skipped.")
    st.caption("This tracker records what the user selects. It does not verify medicine intake or change stock.")


# --------------------------- Intake history ---------------------------
elif page == "Intake History":
    st.title("Intake History")
    rows = dose_history()
    if rows:
        data = [{"Medicine": r["name"] or "Deleted medicine", "Scheduled for": r["scheduled_for"],
                 "Status": r["status"], "Recorded at": r["recorded_at"]} for r in rows]
        st.dataframe(data, use_container_width=True, hide_index=True)
        output = io.StringIO()
        writer = csv.DictWriter(output, fieldnames=list(data[0].keys()))
        writer.writeheader()
        writer.writerows(data)
        st.download_button("Download history CSV", output.getvalue(), "meditrack_intake_history.csv", "text/csv")
    else:
        st.info("No intake events recorded yet.")
    st.caption("Missed reminders are not automatically confirmed as missed doses in this version.")


# --------------------------- AI Assistant ---------------------------
elif page == "AI Assistant":
    st.title("AI Assistant")
    st.caption("General medicine information only. Do not use AI output to make treatment or dose decisions.")
    lang = st.selectbox("Response language", ["English", "Urdu"])
    provider = st.radio("AI provider", ["Groq", "Hugging Face"], horizontal=True)
    if st.session_state.messages:
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
    audio = st.audio_input("Record a question (optional)")
    if audio and st.button("Transcribe voice"):
        try:
            st.session_state.voice_text = speech_to_text(audio.getvalue(), lang)
            st.success("Voice transcribed. Review the text below.")
        except Exception as exc:
            st.error(f"Voice transcription failed: {exc}")
    if st.session_state.voice_text:
        st.text_area("Recognised words — review before sending", key="voice_text")
    question = st.text_area("Ask a question", key="question_box", placeholder="For example: What information is usually printed on a medicine package?")
    col1, col2 = st.columns([1, 1])
    ask = col1.button("Ask AI", type="primary")
    col2.button("Clear conversation", key="clear_conversation_button", on_click=clear_conversation)
    if ask:
        prompt = question.strip() or st.session_state.voice_text.strip()
        if not prompt:
            st.warning("Enter or transcribe a question first.")
        else:
            st.session_state.messages.append({"role": "user", "content": prompt})
            try:
                answer = chat_answer(prompt, lang, provider, st.session_state.messages[:-1])
                st.session_state.messages.append({"role": "assistant", "content": answer})
                st.session_state.last_answer = answer
                st.rerun()
            except Exception as exc:
                st.session_state.messages.pop()
                st.error(f"AI request failed: {exc}")
    if st.session_state.last_answer and st.button("Speak last answer"):
        try:
            st.audio(speak(st.session_state.last_answer, lang), format="audio/mp3")
        except Exception as exc:
            st.error(f"Text-to-speech failed: {exc}")


# --------------------------- Package reader ---------------------------
elif page == "Package Reader":
    st.title("Medicine Package Reader")
    st.write("Upload a clear photo of the outer package or label. The AI can only describe text that is visible.")
    image_file = st.file_uploader("Upload package image", type=["png", "jpg", "jpeg"], key="package_upload")
    prompt = st.text_area("What should be read?", "Read the visible medicine name, strength, dosage form, expiry date, batch number and manufacturer. Mark anything unclear as unclear.")
    if image_file and st.button("Read package"):
        try:
            result = image_question(image_file.getvalue(), image_file.type or "image/jpeg", prompt)
            st.session_state.package_result = result
        except Exception as exc:
            st.error(f"Package reading failed: {exc}")
    if st.session_state.package_result:
        st.subheader("Extracted visible information")
        st.write(st.session_state.package_result)
    st.warning("This feature does not authenticate products, identify loose pills, or confirm whether a medicine is safe or suitable.")


# --------------------------- Barcode lookup ---------------------------
elif page == "Barcode Lookup":
    st.title("Medicine Code Lookup")
    st.info("This demo searches the US FDA NDC database. It does not support ordinary retail EAN/UPC barcodes or guarantee coverage of Pakistani products.")
    code = st.text_input("Enter 10- or 11-digit NDC-style code")
    if st.button("Search code"):
        try:
            if not code.strip():
                st.warning("Enter a code first.")
            else:
                results = barcode_lookup(code.strip())
                st.session_state.barcode_results = results
                if not results:
                    st.info("No matching FDA NDC package record was found.")
        except Exception as exc:
            st.error(f"Lookup failed: {exc}")
    for item in st.session_state.barcode_results:
        st.write(f"**{item.get('brand_name') or item.get('generic_name') or 'Name unavailable'}**")
        st.write(f"Labeler: {item.get('labeler_name', 'Not listed')}")
        st.write(f"Product NDC: {item.get('product_ndc', 'Not listed')}")
        st.write(f"Dosage form: {item.get('dosage_form', 'Not listed')}")
        st.divider()


# --------------------------- Medicine reports ---------------------------
elif page == "Medicine Reports":
    st.title("Medicine Information Reports")
    query = st.text_input("Search FDA label database by brand or generic name")
    if st.button("Search medicine information"):
        try:
            if not query.strip():
                st.warning("Enter a medicine name.")
            else:
                results = medicine_report(query.strip())
                st.session_state["report_results"] = results
                if not results:
                    st.info("No matching FDA label found.")
        except Exception as exc:
            st.error(f"Report search failed: {exc}")
    for item in st.session_state.get("report_results", []):
        openfda = item.get("openfda", {})
        st.subheader(", ".join(openfda.get("brand_name", [])[:2]) or ", ".join(openfda.get("generic_name", [])[:2]) or "FDA label")
        for field, label in [("indications_and_usage", "Indications and usage"),
                             ("warnings", "Warnings"), ("dosage_and_administration", "Dosage and administration")]:
            values = item.get(field, [])
            if values:
                with st.expander(label):
                    st.write(values[0][:5000])
        st.caption("FDA label information is US-focused and may not cover local products. Confirm details with a qualified professional.")


# --------------------------- Activity history ---------------------------
elif page == "Activity History":
    st.title("Activity History")
    rows = activity_all()
    if rows:
        st.dataframe([{"Action": r["action"], "Details": r["detail"], "Time": r["created_at"]} for r in rows],
                     use_container_width=True, hide_index=True)
    else:
        st.info("No activity recorded yet.")


# --------------------------- Settings ---------------------------
elif page == "Settings & About":
    st.title("Settings & About")
    st.markdown("### API configuration")
    st.write("MediTrack uses Groq for AI chat, voice transcription and package-image reading, and Hugging Face for an alternative text-chat provider.")
    st.code('GROQ_API_KEY = "your_groq_key"\nHF_TOKEN = "your_huggingface_token"\n# Optional model override:\nHF_CHAT_MODEL = "Qwen/Qwen2.5-7B-Instruct"', language="toml")
    st.caption("Add these values in Streamlit Cloud → App settings → Secrets. Never commit real API keys to GitHub.")
    st.markdown("### Data and privacy")
    st.write("This single-user educational demonstration stores records in a local SQLite file. Hosted local files may not be permanent, and a public app may be accessible to other visitors. Use fictional demo data only; do not enter real or sensitive patient records.")
    st.markdown("### Limitations")
    st.markdown("""
    - AI output can be inaccurate; verify medicine information with a qualified healthcare professional.
    - No diagnosis, prescribing, personal dose calculations or treatment changes.
    - Package reader extracts visible package text only; it cannot authenticate a product or identify loose pills.
    - Barcode and FDA label results are US-focused and may not include Pakistani products.
    - Reminders appear inside the app; no background push notifications or SMS are sent.
    - This demo does not verify medicine intake or automatically reduce stock.
    """)
    st.markdown("### Technology")
    st.write("Python · Streamlit · Groq API · Hugging Face Inference API · gTTS · SQLite · OpenFDA API · GitHub · Streamlit Community Cloud")

st.markdown("---")
st.caption("MediTrack · Educational medicine-management demonstration · Always verify medicine information with a qualified healthcare professional.")
