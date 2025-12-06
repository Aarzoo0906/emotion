import os
os.environ['TF_USE_LEGACY_KERAS'] = '1'  # Use Keras 2 (required for DeepFace)
import sqlite3
import base64
from datetime import datetime
from pathlib import Path
from flask import Flask, render_template, request, jsonify, redirect, url_for, session, flash, send_from_directory
from werkzeug.security import generate_password_hash, check_password_hash
from deepface import DeepFace
import numpy as np
import cv2

BASE_DIR = Path(__file__).parent.resolve()
DB_PATH = BASE_DIR / "data" / "app.db"
SNAP_DIR = BASE_DIR / "static" / "snapshots"
MUSIC_DIR = BASE_DIR / "static" / "music"
TEAM_DIR = BASE_DIR / "static" / "team"

# Create directories
for d in [BASE_DIR / "data", SNAP_DIR, MUSIC_DIR, TEAM_DIR]:
    d.mkdir(exist_ok=True)

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET", "super-secret-key-change-in-prod")
app.config['MAX_CONTENT_LENGTH'] = 32 * 1024 * 1024

def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT UNIQUE NOT NULL,
        password_hash TEXT NOT NULL,
        created_at TEXT
    )''')
    c.execute('''CREATE TABLE IF NOT EXISTS records (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER,
        timestamp TEXT,
        emotion TEXT,
        score REAL,
        image_path TEXT,
        FOREIGN KEY(user_id) REFERENCES users(id)
    )''')
    conn.commit()
    conn.close()

init_db()

def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

# === Routes ===
@app.route("/")
def index():
    if "user_id" not in session:
        return redirect(url_for("login"))
    return render_template("index.html", username=session["username"])

@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        username = request.form["username"].strip()
        password = request.form["password"].strip()
        if not username or not password:
            flash("Username and password required!", "error")
            return redirect(url_for("register"))
        try:
            conn = get_db()
            conn.execute("INSERT INTO users (username, password_hash, created_at) VALUES (?, ?, ?)",
                        (username, generate_password_hash(password), datetime.utcnow().isoformat()))
            conn.commit()
            flash("Registered successfully! Please login.", "success")
            return redirect(url_for("login"))
        except sqlite3.IntegrityError:
            flash("Username already taken!", "error")
        finally:
            conn.close()
    return render_template("register.html")

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form["username"].strip()
        password = request.form["password"].strip()
        conn = get_db()
        user = conn.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()
        conn.close()
        if user and check_password_hash(user["password_hash"], password):
            session["user_id"] = user["id"]
            session["username"] = user["username"]
            flash("Welcome back!", "success")
            return redirect(url_for("index"))
        flash("Invalid credentials", "error")
    return render_template("login.html")

@app.route("/logout")
def logout():
    session.clear()
    flash("Logged out successfully", "info")
    return redirect(url_for("login"))

@app.route("/detect", methods=["POST"])
def detect():
    data = request.get_json()
    if not data or "image" not in data:
        return jsonify({"error": "No image"}), 400

    try:
        img_data = data["image"].split(",")[1]
        img_bytes = base64.b64decode(img_data)
        nparr = np.frombuffer(img_bytes, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        result = DeepFace.analyze(
            img_array=frame,
            actions=["emotion"],
            enforce_detection=False,
            silent=True
        )[0]  # DeepFace returns list

        emotion = result["dominant_emotion"]
        confidence = result["emotion"][emotion]

        return jsonify({
            "emotion": emotion,
            "score": round(confidence, 2)
        })
    except Exception as e:
        return jsonify({"emotion": "no_face", "score": 0})

@app.route("/api/save_record", methods=["POST"])
def save_record():
    if "user_id" not in session:
        return jsonify({"error": "Login required"}), 401

    data = request.json
    image_b64 = data.get("image_base64", "").split(",")[-1]
    emotion = data.get("emotion")
    score = data.get("score", 0)
    timestamp = data.get("timestamp", datetime.utcnow().isoformat())

    filename = f"snap_{int(datetime.now().timestamp()*1000)}.jpg"
    filepath = SNAP_DIR / filename
    with open(filepath, "wb") as f:
        f.write(base64.b64decode(image_b64))

    image_path = f"/static/snapshots/{filename}"

    conn = get_db()
    conn.execute("INSERT INTO records (user_id, timestamp, emotion, score, image_path) VALUES (?, ?, ?, ?, ?)",
                (session["user_id"], timestamp, emotion, score, image_path))
    conn.commit()
    conn.close()

    return jsonify({"status": "ok", "image_path": image_path})

@app.route("/api/records")
def get_records():
    if "user_id" not in session:
        return jsonify([])
    conn = get_db()
    rows = conn.execute("SELECT * FROM records WHERE user_id = ? ORDER BY id DESC LIMIT 100", 
                       (session["user_id"],)).fetchall()
    return jsonify([dict(row) for row in rows])

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)