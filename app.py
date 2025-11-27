import os
import sqlite3
import base64
from datetime import datetime, date
from io import BytesIO

import cv2
from PIL import Image
from flask import (
    Flask, render_template, request, redirect,
    url_for, flash, session
)

# ---------------------- Flask setup ---------------------- #

app = Flask(__name__)
app.secret_key = "super_secret_key_for_demo"

BASE_DIR = os.path.dirname(__file__)
STATIC_DIR = os.path.join(BASE_DIR, "static")
UPLOAD_FOLDER = os.path.join(STATIC_DIR, "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

DB_PATH = os.path.join(BASE_DIR, "health_data.db")

# in-memory latest results for current patient
session_data = {
    "symptom_result": None,
    "mental_result": None,
    "face_result": None
}


# ---------------------- DB helpers ---------------------- #

def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_db()
    cur = conn.cursor()

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS patients (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            dob TEXT NOT NULL,
            gender TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS reports (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id INTEGER NOT NULL,
            created_at TEXT NOT NULL,
            symptoms_text TEXT,
            symptom_risk TEXT,
            mental_text TEXT,
            mental_mood TEXT,
            mental_stress TEXT,
            face_emotion TEXT,
            face_count INTEGER,
            face_image_path TEXT,
            FOREIGN KEY(patient_id) REFERENCES patients(id)
        )
        """
    )

    conn.commit()
    conn.close()


def create_patient(name, dob_str, gender):
    conn = get_db()
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO patients (name, dob, gender, created_at) VALUES (?, ?, ?, ?)",
        (name, dob_str, gender, datetime.now().isoformat())
    )
    conn.commit()
    pid = cur.lastrowid
    conn.close()
    return pid


def get_patient(pid):
    conn = get_db()
    cur = conn.cursor()
    cur.execute("SELECT * FROM patients WHERE id = ?", (pid,))
    row = cur.fetchone()
    conn.close()
    return row


def save_report(patient_id):
    """Save combined results to DB and return report id."""
    conn = get_db()
    cur = conn.cursor()

    s_res = session_data.get("symptom_result") or {}
    m_res = session_data.get("mental_result") or {}
    f_res = session_data.get("face_result") or {}

    cur.execute(
        """
        INSERT INTO reports (
            patient_id, created_at,
            symptoms_text, symptom_risk,
            mental_text, mental_mood, mental_stress,
            face_emotion, face_count, face_image_path
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            patient_id,
            datetime.now().isoformat(),
            s_res.get("symptoms_text"),
            s_res.get("risk_level"),
            m_res.get("text"),
            m_res.get("mood"),
            m_res.get("stress_level"),
            f_res.get("emotion"),
            f_res.get("face_count"),
            f_res.get("image_rel_path")
        )
    )
    conn.commit()
    rid = cur.lastrowid
    conn.close()
    return rid


def get_report(report_id):
    conn = get_db()
    cur = conn.cursor()
    cur.execute(
        """
        SELECT r.*, p.name, p.dob, p.gender
        FROM reports r
        JOIN patients p ON r.patient_id = p.id
        WHERE r.id = ?
        """,
        (report_id,)
    )
    row = cur.fetchone()
    conn.close()
    return row


def calculate_age(dob_str):
    dob = datetime.strptime(dob_str, "%Y-%m-%d").date()
    today = date.today()
    return (
        today.year
        - dob.year
        - ((today.month, today.day) < (dob.month, dob.day))
    )


# ---------------------- AI: Symptom analyzer ---------------------- #

def analyze_symptoms(symptoms_text: str):
    text = symptoms_text.lower().strip()

    # extra normalisations (you can add more)
    text = text.replace("my head is paining", "headache")
    text = text.replace("head is paining", "headache")
    text = text.replace("head is aching", "headache")

    text = text.replace("nose is running", "runny nose")
    text = text.replace("nose running", "runny nose")
    text = text.replace("running nose", "runny nose")

    conditions = [
        {
            "name": "Common Cold",
            "description": "Usually caused by a viral infection of the nose and throat.",
            "keywords": [
                "cold", "cough", "sore throat", "runny nose",
                "sneezing", "blocked nose", "nose block",
                "mild fever", "slight fever", "headache"
            ],
            "base_risk": "Low",
        },
        {
            "name": "Allergic Rhinitis",
            "description": "Allergy-related runny or blocked nose, often with sneezing.",
            "keywords": [
                "runny nose", "sneezing", "itchy nose",
                "allergy", "dust allergy", "pollen",
                "nose irritation"
            ],
            "base_risk": "Low",
        },
        {
            "name": "Viral Fever / Flu",
            "description": "Fever with body pain, tiredness and sometimes cough or cold.",
            "keywords": [
                "fever", "high fever", "chills", "shivering",
                "body pain", "body ache", "tired", "weakness",
                "dry cough"
            ],
            "base_risk": "Medium",
        },
        {
            "name": "Gastric Infection / Food Poisoning",
            "description": "Stomach upset related to food, infection or indigestion.",
            "keywords": [
                "stomach pain", "abdominal pain", "loose motion",
                "diarrhea", "vomiting", "nausea", "gas",
                "acidity", "burning in chest"
            ],
            "base_risk": "Medium",
        },
        {
            "name": "Tension Headache / Simple Headache",
            "description": "Mild to moderate headache often related to stress or strain.",
            "keywords": [
                "headache", "head pain", "mild headache",
                "slight headache", "pain in head", "pressure in head"
            ],
            "base_risk": "Low",
        },
        {
            "name": "Migraine (Severe Headache)",
            "description": "Severe, throbbing headache often with nausea or sensitivity to light.",
            "keywords": [
                "severe headache", "worst headache", "one side headache",
                "migraine", "light sensitivity", "sound sensitivity",
                "nausea with headache"
            ],
            "base_risk": "Medium",
        },
        {
            "name": "Possible Cardiac / Respiratory Issue",
            "description": "Chest pain or breathing difficulty can sometimes be an emergency.",
            "keywords": [
                "chest pain", "tightness in chest", "pressure in chest",
                "shortness of breath", "breathless", "cannot breathe"
            ],
            "base_risk": "High",
        },
        {
            "name": "Possible COVID-like Illness",
            "description": "Combination of fever, dry cough and breathing difficulty.",
            "keywords": [
                "loss of smell", "loss of taste", "dry cough",
                "fever", "breathing difficulty"
            ],
            "base_risk": "Medium",
        },
    ]

    severe_words = ["severe", "very high", "unbearable", "worst", "cannot tolerate", "too much"]
    moderate_words = ["moderate", "getting worse", "increasing", "a lot"]

    matches = []
    for cond in conditions:
        score = 0
        for kw in cond["keywords"]:
            if kw in text:
                score += 2 if " " in kw else 1
        if score > 0:
            matches.append(
                {
                    "condition": cond["name"],
                    "description": cond["description"],
                    "score": score,
                    "base_risk": cond["base_risk"],
                }
            )

    if not matches:
        result_conditions = [
            {
                "condition": "No clear match",
                "description": "Symptoms do not clearly match the patterns in this simple model.",
                "advice": [
                    "Please consult a registered medical practitioner for accurate diagnosis.",
                    "Avoid self-medication without medical guidance.",
                ],
                "score": 0,
            }
        ]
        final_risk = "Low"
    else:
        matches.sort(key=lambda x: x["score"], reverse=True)
        top_matches = matches[:3]

        result_conditions = []
        for m in top_matches:
            if m["base_risk"] == "Low":
                advice = [
                    "Monitor your symptoms for 1–2 days.",
                    "Take rest, stay hydrated, and avoid junk food.",
                    "If symptoms increase or new serious symptoms appear, visit a doctor.",
                ]
            elif m["base_risk"] == "Medium":
                advice = [
                    "Take adequate rest and fluids.",
                    "If symptoms persist beyond 2–3 days or disturb your routine, consult a doctor.",
                    "Avoid self-medication without prescription.",
                ]
            else:
                advice = [
                    "Do NOT ignore these symptoms.",
                    "Consult a doctor or emergency services as soon as possible.",
                    "Avoid heavy physical activity until checked.",
                ]

            result_conditions.append(
                {
                    "condition": m["condition"],
                    "description": m["description"],
                    "advice": advice,
                    "score": m["score"],
                }
            )

        risk_order = {"Low": 1, "Medium": 2, "High": 3}
        max_base = max(risk_order[m["base_risk"]] for m in matches)
        final_risk = "High" if max_base == 3 else "Medium" if max_base == 2 else "Low"

        if any(w in text for w in severe_words):
            final_risk = "High"
        elif any(w in text for w in moderate_words) and final_risk == "Low":
            final_risk = "Medium"

    return {
        "symptoms_text": symptoms_text,
        "possible_conditions": result_conditions,
        "risk_level": final_risk,
    }


# ---------------------- AI: Mental analyzer ---------------------- #

def analyze_mental(text: str):
    lower = text.lower()

    negative_words = [
        "sad", "depressed", "tired", "anxious", "anxiety", "stress", "stressed",
        "overthinking", "crying", "lonely", "alone", "angry", "upset", "hopeless"
    ]
    positive_words = [
        "happy", "excited", "relaxed", "calm", "peaceful", "good", "motivated",
        "confident", "grateful"
    ]

    score = 0
    for w in positive_words:
        if w in lower:
            score += 1
    for w in negative_words:
        if w in lower:
            score -= 1

    if score >= 2:
        mood = "Positive"
        stress_level = "Low"
    elif -1 <= score <= 1:
        mood = "Neutral / Mixed"
        stress_level = "Medium"
    else:
        mood = "Negative"
        stress_level = "High"

    suggestions = []
    if stress_level == "Low":
        suggestions = [
            "Keep following your current routine.",
            "Maintain hobbies and physical activity.",
            "Practice gratitude or journaling."
        ]
    elif stress_level == "Medium":
        suggestions = [
            "Take short breaks between tasks.",
            "Try 5–10 minutes of deep breathing.",
            "Limit social media and screen time before sleep."
        ]
    else:
        suggestions = [
            "Talk to a trusted friend or family member.",
            "Practice guided meditation or relaxation music.",
            "If feelings persist, consider consulting a counselor or therapist.",
        ]

    red_flags = any(k in lower for k in ["end my life", "suicide", "hurt myself", "can't live"])

    return {
        "text": text,
        "mood": mood,
        "stress_level": stress_level,
        "suggestions": suggestions,
        "red_flags": red_flags
    }


# ---------------------- AI: Diet plan generator ---------------------- #

def generate_diet_plan(profile: dict, symptom_result: dict, mental_result: dict):
    """
    Basic rule-based diet & lifestyle suggestions.
    """
    height = profile.get("height_cm")
    weight = profile.get("weight_kg")
    diabetes = profile.get("diabetes") == "yes"
    bp = profile.get("bp") == "yes"
    food_pref = profile.get("food_pref", "mixed")
    activity = profile.get("activity_level", "light")

    bmi = None
    bmi_status = "Unknown"
    try:
        if height and weight and height > 0:
            height_m = height / 100
            bmi = round(weight / (height_m ** 2), 1)
            if bmi < 18.5:
                bmi_status = "Underweight"
            elif bmi < 23:
                bmi_status = "Normal (Ideal for Asians)"
            elif bmi < 27.5:
                bmi_status = "Overweight"
            else:
                bmi_status = "Obese"
    except Exception:
        pass

    plan = {
        "bmi": bmi,
        "bmi_status": bmi_status,
        "calorie_note": "",
        "meals": {
            "breakfast": [],
            "mid_morning": [],
            "lunch": [],
            "evening": [],
            "dinner": []
        },
        "lifestyle": [],
        "special_notes": []
    }

    if activity == "sedentary":
        plan["calorie_note"] = "Sitting job / low activity – prefer lighter meals with more vegetables."
    elif activity == "light":
        plan["calorie_note"] = "Light activity – balanced diet is recommended."
    else:
        plan["calorie_note"] = "High activity – ensure enough complex carbs and protein."

    if food_pref == "veg":
        plan["meals"]["breakfast"] = [
            "Idli / dosa / upma with sambar (less oil)",
            "1 glass milk or curd"
        ]
        plan["meals"]["lunch"] = [
            "2–3 chapati or 1 cup rice",
            "Dal / sambar + 1 bowl sabji",
            "Salad (cucumber, carrot, tomato)"
        ]
        plan["meals"]["dinner"] = [
            "2 chapati + sabji + dal",
            "Avoid very heavy or fried food at night"
        ]
    elif food_pref == "nonveg":
        plan["meals"]["breakfast"] = [
            "Egg omelette / boiled eggs + 1–2 slices brown bread",
            "1 glass milk / buttermilk"
        ]
        plan["meals"]["lunch"] = [
            "1 cup rice or 2 chapati",
            "Dal + grilled / lightly cooked chicken/fish",
            "Salad"
        ]
        plan["meals"]["dinner"] = [
            "2 chapati + light non-veg (grilled / boiled) or paneer",
            "Avoid deep fried items at night"
        ]
    else:  # mixed
        plan["meals"]["breakfast"] = [
            "Poha / upma / eggs with 1 fruit",
            "Tea/coffee without much sugar"
        ]
        plan["meals"]["lunch"] = [
            "2 chapati + sabji + dal",
            "Optional: small portion of chicken/fish",
            "Salad"
        ]
        plan["meals"]["dinner"] = [
            "2 chapati / 1 bowl khichdi",
            "Light sabji / dal"
        ]

    plan["meals"]["mid_morning"] = [
        "1 fruit (banana / apple / orange)",
        "Handful of nuts (badam / walnut) if possible"
    ]
    plan["meals"]["evening"] = [
        "Green tea / lemon water",
        "Roasted chana / sprouts / light snack"
    ]

    if diabetes:
        plan["special_notes"].append("You marked Diabetes: avoid sugary drinks, sweets, and refined flour.")
        plan["meals"]["breakfast"].append("Prefer low GI options like oats or millet upma.")
    if bp:
        plan["special_notes"].append("You marked High BP: keep salt low, avoid pickles and processed snacks.")
        plan["lifestyle"].append("Check BP regularly and reduce salty packaged foods.")

    stress_level = mental_result.get("stress_level")
    if stress_level == "High":
        plan["lifestyle"].extend([
            "Add 10–15 minutes of deep breathing / meditation daily.",
            "Try to maintain a fixed sleep schedule."
        ])
        plan["special_notes"].append(
            "High stress: include calming foods like banana, curd, warm milk (if not allergic)."
        )
    elif stress_level == "Medium":
        plan["lifestyle"].append("Take 5-minute breaks every 1 hour of study / work.")
    else:
        plan["lifestyle"].append("Continue your current routine; keep some time for hobbies.")

    risk = symptom_result.get("risk_level")
    if risk == "High":
        plan["special_notes"].append(
            "Your physical symptoms were marked HIGH RISK – diet plan is supportive only. Please consult a doctor."
        )

    return plan


# ---------------------- AI: Face + emotion (OpenCV) ---------------------- #

def analyze_face_emotion(image_path: str):
    """
    Detect faces with OpenCV and estimate a simple emotion (happy / neutral)
    using a smile detector.
    """
    try:
        img = cv2.imread(image_path)
        if img is None:
            return {
                "face_count": None,
                "emotion": None,
                "error": "Could not read the captured image."
            }

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        smile_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_smile.xml"
        )

        faces = face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80)
        )
        face_count = len(faces)

        emotion = None

        if face_count > 0:
            (x, y, w, h) = faces[0]
            roi_gray = gray[y:y + h, x:x + w]

            smiles = smile_cascade.detectMultiScale(
                roi_gray, scaleFactor=1.7, minNeighbors=22
            )

            if len(smiles) > 0:
                emotion = "happy"
            else:
                emotion = "neutral"
        else:
            emotion = None

        return {
            "face_count": face_count,
            "emotion": emotion,
            "error": None
        }

    except Exception as e:
        return {
            "face_count": None,
            "emotion": None,
            "error": f"OpenCV error: {str(e)[:120]}"
        }


# ---------------------- Routes ---------------------- #

@app.route("/", methods=["GET", "POST"])
def index():
    patient = None
    age = None

    if request.method == "POST":
        name = request.form.get("name", "").strip()
        dob = request.form.get("dob", "").strip()
        gender = request.form.get("gender", "").strip()

        if not name or not dob or not gender:
            flash("Please fill all details.", "error")
            return redirect(url_for("index"))

        pid = create_patient(name, dob, gender)
        session["patient_id"] = pid
        flash("Patient registered. You can now start the checks.", "info")
        return redirect(url_for("dashboard"))

    pid = session.get("patient_id")
    if pid:
        patient = get_patient(pid)
        if patient:
            age = calculate_age(patient["dob"])

    return render_template("index.html", patient=patient, age=age, data=session_data)


@app.route("/symptom-checker", methods=["GET", "POST"])
def symptom_checker():
    result = None
    if request.method == "POST":
        symptoms_text = request.form.get("symptoms", "").strip()
        if not symptoms_text:
            flash("Please enter your symptoms.", "error")
            return redirect(url_for("symptom_checker"))

        result = analyze_symptoms(symptoms_text)
        session_data["symptom_result"] = result

    return render_template("symptom_checker.html", result=result)


@app.route("/mental-health", methods=["GET", "POST"])
def mental_health():
    result = None
    if request.method == "POST":
        text = request.form.get("mood_text", "").strip()
        if not text:
            flash("Please describe how you are feeling.", "error")
            return redirect(url_for("mental_health"))

        result = analyze_mental(text)
        session_data["mental_result"] = result

    return render_template("mental_health.html", result=result)


@app.route("/diet-plan", methods=["GET", "POST"])
def diet_plan():
    profile = None
    result = None

    if request.method == "POST":
        try:
            age = int(request.form.get("age")) if request.form.get("age") else None
        except ValueError:
            age = None

        try:
            height_cm = float(request.form.get("height_cm")) if request.form.get("height_cm") else None
        except ValueError:
            height_cm = None

        try:
            weight_kg = float(request.form.get("weight_kg")) if request.form.get("weight_kg") else None
        except ValueError:
            weight_kg = None

        diabetes = request.form.get("diabetes", "no")
        bp = request.form.get("bp", "no")
        food_pref = request.form.get("food_pref", "mixed")
        activity_level = request.form.get("activity_level", "light")

        profile = {
            "age": age,
            "height_cm": height_cm,
            "weight_kg": weight_kg,
            "diabetes": diabetes,
            "bp": bp,
            "food_pref": food_pref,
            "activity_level": activity_level
        }

        symptom_result = session_data.get("symptom_result") or {"risk_level": "Low"}
        mental_result = session_data.get("mental_result") or {"stress_level": "Medium"}

        result = generate_diet_plan(profile, symptom_result, mental_result)

    return render_template("diet_plan.html", profile=profile, result=result)


@app.route("/face-scan", methods=["GET", "POST"])
def face_scan():
    face_result = None
    report_id = None

    if request.method == "POST":
        captured = request.form.get("captured_image", "")

        if not captured:
            flash("First allow camera and capture your face.", "error")
            return redirect(url_for("face_scan"))

        try:
            header, encoded = captured.split(",", 1)
            img_bytes = base64.b64decode(encoded)
            img = Image.open(BytesIO(img_bytes))

            filename = datetime.now().strftime("%Y%m%d_%H%M%S") + ".jpg"
            save_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
            img.save(save_path)

            analysis = analyze_face_emotion(save_path)
            # store as URL path with forward slash
            analysis["image_rel_path"] = f"uploads/{filename}"
            face_result = analysis
            session_data["face_result"] = face_result

            pid = session.get("patient_id")
            if pid:
                report_id = save_report(pid)
            else:
                flash("Patient details not found. Go to Home and fill details first.", "error")

        except Exception as e:
            flash(f"Error processing image: {str(e)[:120]}", "error")

    return render_template("face_scan.html", face_result=face_result, report_id=report_id)


@app.route("/dashboard")
def dashboard():
    patient = None
    age = None
    pid = session.get("patient_id")
    if pid:
        patient = get_patient(pid)
        if patient:
            age = calculate_age(patient["dob"])
    return render_template("dashboard.html", data=session_data, patient=patient, age=age)


@app.route("/report/<int:report_id>")
def report(report_id):
    row = get_report(report_id)
    if not row:
        flash("Report not found.", "error")
        return redirect(url_for("dashboard"))

    age = calculate_age(row["dob"])

    return render_template("report.html", report=row, age=age)


# ---------------------- Main ---------------------- #

if __name__ == "__main__":
    init_db()
    app.run(debug=True)
