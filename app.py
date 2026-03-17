from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import pandas as pd
import sqlite3

app = Flask(__name__)
CORS(app)

model = joblib.load("model/risk_model.pkl")
DATABASE = "study_planner.db"

subject_knowledge = {
    "JavaScript": {
        "topics": ["Variables", "Functions", "Loops", "DOM", "Events"],
        "difficulty": "Medium"
    },
    "HTML": {
        "topics": ["Tags", "Forms", "Tables", "Semantic Elements"],
        "difficulty": "Easy"
    },
    "CSS": {
        "topics": ["Selectors", "Box Model", "Flexbox", "Grid"],
        "difficulty": "Medium"
    },
    "Python": {
        "topics": ["Variables", "Conditions", "Loops", "Functions"],
        "difficulty": "Medium"
    }
}


def init_db():
    conn = sqlite3.connect(DATABASE)
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            email TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_email TEXT,
            subject TEXT,
            weak_topics TEXT,
            attendance_percentage INTEGER,
            quiz_score INTEGER,
            assignment_score INTEGER,
            mid_exam_score INTEGER,
            study_hours_per_week INTEGER,
            sleep_hours INTEGER,
            exam_days_left INTEGER,
            weak_topic_count INTEGER,
            prediction TEXT,
            recommended_study_hours INTEGER,
            priority TEXT,
            advice TEXT,
            subject_difficulty TEXT,
            priority_topics TEXT,
            topic_advice TEXT,
            risk_score REAL,
            predicted_final_mark REAL,
            confidence_level TEXT
        )
    """)

    conn.commit()
    conn.close()


def calculate_risk_score(data):
    attendance = float(data["attendance_percentage"])
    quiz = float(data["quiz_score"])
    assignment = float(data["assignment_score"])
    mid_exam = float(data["mid_exam_score"])
    study_hours = float(data["study_hours_per_week"])
    sleep_hours = float(data["sleep_hours"])
    exam_days_left = float(data["exam_days_left"])
    weak_topic_count = float(data["weak_topic_count"])

    score = 0
    score += max(0, 80 - attendance) * 0.5
    score += max(0, 70 - quiz) * 0.6
    score += max(0, 70 - assignment) * 0.5
    score += max(0, 65 - mid_exam) * 0.7
    score += max(0, 8 - study_hours) * 2
    score += max(0, 6 - sleep_hours) * 2
    score += max(0, 10 - exam_days_left) * 1.5
    score += weak_topic_count * 4

    return round(min(score, 100), 1)


def predict_final_mark(data):
    attendance = float(data["attendance_percentage"])
    quiz = float(data["quiz_score"])
    assignment = float(data["assignment_score"])
    mid_exam = float(data["mid_exam_score"])
    study_hours = float(data["study_hours_per_week"])
    weak_topic_count = float(data["weak_topic_count"])

    estimated_mark = (
        attendance * 0.15 +
        quiz * 0.20 +
        assignment * 0.20 +
        mid_exam * 0.30 +
        min(study_hours * 3, 15) -
        weak_topic_count * 2
    )

    return round(max(0, min(estimated_mark, 100)), 1)


def get_confidence_level(risk_score):
    if risk_score >= 70:
        return "High Risk"
    elif risk_score >= 40:
        return "Moderate Risk"
    return "Low Risk"


def generate_study_plan(data, prediction, risk_score):
    weak_topic_count = int(data["weak_topic_count"])
    study_hours = int(data["study_hours_per_week"])
    exam_days_left = int(data["exam_days_left"])
    attendance = int(data["attendance_percentage"])

    recommended_hours = study_hours
    priority = "Medium"
    advice = "Maintain your current study routine and keep revising consistently."

    if prediction == "At Risk":
        recommended_hours = max(study_hours + 6, 10)
        priority = "High"
        advice = "Focus on weak topics immediately and revise daily."

        if weak_topic_count >= 5:
            recommended_hours += 2
            advice += " Break weak topics into smaller daily tasks."

        if exam_days_left <= 10:
            recommended_hours += 2
            advice += " Your exam is close, so practice past papers every day."

        if attendance < 70:
            advice += " Review missed lessons and improve participation."

        if risk_score >= 80:
            recommended_hours += 2
            advice += " Your risk score is very high, so prioritize urgent revision."

    else:
        recommended_hours = max(study_hours, 8)
        priority = "Low"
        advice = "You are doing well. Keep strengthening weak areas."

        if weak_topic_count >= 3:
            priority = "Medium"
            advice = "You are generally safe, but revise weak topics before the exam."

    return {
        "recommended_study_hours": recommended_hours,
        "priority": priority,
        "advice": advice
    }


def analyze_semantic_topics(subject, weak_topics):
    subject = subject.strip()

    if subject not in subject_knowledge:
        return {
            "subject_difficulty": "Unknown",
            "priority_topics": weak_topics if weak_topics else ["General Revision"],
            "topic_advice": "Subject not found in the knowledge base. Review the listed weak topics carefully."
        }

    subject_info = subject_knowledge[subject]
    difficulty = subject_info["difficulty"]
    valid_topics = subject_info["topics"]

    matched_weak_topics = [topic for topic in weak_topics if topic in valid_topics]

    if not matched_weak_topics:
        matched_weak_topics = weak_topics if weak_topics else [subject]

    if difficulty == "Easy":
        topic_advice = "This subject is easier, so focus on regular practice and accuracy."
    elif difficulty == "Medium":
        topic_advice = "This subject needs steady concept practice and problem-solving."
    else:
        topic_advice = "This is a difficult subject, so revise fundamentals step by step."

    if len(matched_weak_topics) >= 3:
        topic_advice += " You have several weak topics, so revise them in priority order."

    return {
        "subject_difficulty": difficulty,
        "priority_topics": matched_weak_topics,
        "topic_advice": topic_advice
    }


def generate_weekly_schedule(subject, priority_topics, recommended_hours):
    days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

    if not priority_topics:
        priority_topics = [subject if subject else "General Revision"]

    study_days = min(7, max(len(priority_topics), 1))
    hours_per_day = round(recommended_hours / study_days, 1)

    schedule = []
    for i, day in enumerate(days):
        topic = priority_topics[i % len(priority_topics)]
        schedule.append({
            "day": day,
            "topic": topic,
            "hours": hours_per_day
        })

    return schedule


def save_prediction(user_email, data, prediction, study_plan, semantic_result, risk_score, predicted_final_mark, confidence_level):
    conn = sqlite3.connect(DATABASE)
    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO predictions (
            user_email,
            subject,
            weak_topics,
            attendance_percentage,
            quiz_score,
            assignment_score,
            mid_exam_score,
            study_hours_per_week,
            sleep_hours,
            exam_days_left,
            weak_topic_count,
            prediction,
            recommended_study_hours,
            priority,
            advice,
            subject_difficulty,
            priority_topics,
            topic_advice,
            risk_score,
            predicted_final_mark,
            confidence_level
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        user_email,
        data.get("subject", ""),
        data.get("weak_topics", ""),
        int(data["attendance_percentage"]),
        int(data["quiz_score"]),
        int(data["assignment_score"]),
        int(data["mid_exam_score"]),
        int(data["study_hours_per_week"]),
        int(data["sleep_hours"]),
        int(data["exam_days_left"]),
        int(data["weak_topic_count"]),
        prediction,
        study_plan["recommended_study_hours"],
        study_plan["priority"],
        study_plan["advice"],
        semantic_result["subject_difficulty"],
        ", ".join(semantic_result["priority_topics"]),
        semantic_result["topic_advice"],
        risk_score,
        predicted_final_mark,
        confidence_level
    ))

    conn.commit()
    conn.close()


@app.route('/')
def home():
    return "Backend is running!"


@app.route('/register', methods=['POST'])
def register():
    data = request.json
    name = data.get("name", "").strip()
    email = data.get("email", "").strip()
    password = data.get("password", "").strip()

    if not name or not email or not password:
        return jsonify({"error": "All fields are required"}), 400

    try:
        conn = sqlite3.connect(DATABASE)
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO users (name, email, password) VALUES (?, ?, ?)",
            (name, email, password)
        )
        conn.commit()
        conn.close()
        return jsonify({"message": "Registration successful"})
    except sqlite3.IntegrityError:
        return jsonify({"error": "Email already exists"}), 400


@app.route('/login', methods=['POST'])
def login():
    data = request.json
    email = data.get("email", "").strip()
    password = data.get("password", "").strip()

    conn = sqlite3.connect(DATABASE)
    cursor = conn.cursor()
    cursor.execute(
        "SELECT name, email FROM users WHERE email = ? AND password = ?",
        (email, password)
    )
    user = cursor.fetchone()
    conn.close()

    if user:
        return jsonify({
            "message": "Login successful",
            "user": {
                "name": user[0],
                "email": user[1]
            }
        })

    return jsonify({"error": "Invalid email or password"}), 401


@app.route('/check-email', methods=['POST'])
def check_email():
    data = request.json
    email = data.get("email", "").strip()

    conn = sqlite3.connect(DATABASE)
    cursor = conn.cursor()
    cursor.execute("SELECT id FROM users WHERE email = ?", (email,))
    user = cursor.fetchone()
    conn.close()

    if user:
        return jsonify({"exists": True})
    return jsonify({"exists": False, "error": "Email not found"}), 404


@app.route('/reset-password', methods=['POST'])
def reset_password():
    data = request.json
    email = data.get("email", "").strip()
    new_password = data.get("new_password", "").strip()

    if not email or not new_password:
        return jsonify({"error": "Email and new password are required"}), 400

    conn = sqlite3.connect(DATABASE)
    cursor = conn.cursor()
    cursor.execute("SELECT id FROM users WHERE email = ?", (email,))
    user = cursor.fetchone()

    if not user:
        conn.close()
        return jsonify({"error": "Email not found"}), 404

    cursor.execute(
        "UPDATE users SET password = ? WHERE email = ?",
        (new_password, email)
    )
    conn.commit()
    conn.close()

    return jsonify({"message": "Password reset successful"})


@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    user_email = data.get("user_email", "").strip()

    try:
        input_data = pd.DataFrame([{
            "attendance_percentage": int(data["attendance_percentage"]),
            "quiz_score": int(data["quiz_score"]),
            "assignment_score": int(data["assignment_score"]),
            "mid_exam_score": int(data["mid_exam_score"]),
            "study_hours_per_week": int(data["study_hours_per_week"]),
            "sleep_hours": int(data["sleep_hours"]),
            "exam_days_left": int(data["exam_days_left"]),
            "weak_topic_count": int(data["weak_topic_count"])
        }])

        prediction = model.predict(input_data)[0]
        risk_score = calculate_risk_score(data)
        predicted_final_mark = predict_final_mark(data)
        confidence_level = get_confidence_level(risk_score)

        study_plan = generate_study_plan(data, prediction, risk_score)

        subject = data.get("subject", "").strip()
        weak_topics_text = data.get("weak_topics", "")
        weak_topics = [topic.strip() for topic in weak_topics_text.split(",") if topic.strip()]

        semantic_result = analyze_semantic_topics(subject, weak_topics)

        weekly_schedule = generate_weekly_schedule(
            subject,
            semantic_result["priority_topics"],
            study_plan["recommended_study_hours"]
        )

        save_prediction(
            user_email,
            data,
            prediction,
            study_plan,
            semantic_result,
            risk_score,
            predicted_final_mark,
            confidence_level
        )

        return jsonify({
            "prediction": prediction,
            "risk_score": risk_score,
            "predicted_final_mark": predicted_final_mark,
            "confidence_level": confidence_level,
            "recommended_study_hours": study_plan["recommended_study_hours"],
            "priority": study_plan["priority"],
            "advice": study_plan["advice"],
            "subject_difficulty": semantic_result["subject_difficulty"],
            "priority_topics": semantic_result["priority_topics"],
            "topic_advice": semantic_result["topic_advice"],
            "weekly_schedule": weekly_schedule
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/history/<user_email>', methods=['GET'])
def get_history(user_email):
    conn = sqlite3.connect(DATABASE)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute(
        "SELECT * FROM predictions WHERE user_email = ? ORDER BY id DESC",
        (user_email,)
    )
    rows = cursor.fetchall()
    conn.close()

    history = [dict(row) for row in rows]
    return jsonify(history)


if __name__ == '__main__':
    init_db()
    app.run(debug=True)