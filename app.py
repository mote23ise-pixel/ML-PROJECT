import re
import pickle
import nltk
import speech_recognition as sr   
from pydub import AudioSegment    
import os                         

from nltk.corpus import stopwords
from flask import Flask, request, jsonify, render_template

nltk.download("stopwords", quiet=True)
STOPWORDS = set(stopwords.words("english"))

app = Flask(__name__)

# Load trained artifacts once at startup
with open("model.pkl", "rb") as f:
    model = pickle.load(f)
with open("vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

LABEL_MAP = {0: "Negative", 1: "Positive"}


def preprocess(text):
    text = text.lower()
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    tokens = [w for w in text.split() if w not in STOPWORDS and len(w) > 1]
    return " ".join(tokens)



def audio_to_text(file_path):
    recognizer = sr.Recognizer()

    # convert to wav if needed
    if not file_path.endswith(".wav"):
        sound = AudioSegment.from_file(file_path)
        wav_path = "temp.wav"
        sound.export(wav_path, format="wav")
        file_path = wav_path

    with sr.AudioFile(file_path) as source:
        audio = recognizer.record(source)

    try:
        text = recognizer.recognize_google(audio)
        return text
    except:
        return None


@app.route("/")
def home():
    return render_template("index.html")



@app.route("/analyze", methods=["POST"])
def analyze():
    data = request.get_json(silent=True)
    if not data or not data.get("text", "").strip():
        return jsonify({"error": "No text provided"}), 400

    cleaned = preprocess(data["text"])
    if not cleaned:
        return jsonify({"error": "Text contains no meaningful words"}), 400

    vec = vectorizer.transform([cleaned])
    label_idx = int(model.predict(vec)[0])
    proba = model.predict_proba(vec)[0]

    sentiment = LABEL_MAP[label_idx]
    confidence = round(float(proba[label_idx]) * 100, 1)

    return jsonify({
        "sentiment": sentiment,
        "confidence": confidence,
        "scores": {
            "Negative": round(float(proba[0]) * 100, 1),
            "Positive": round(float(proba[1]) * 100, 1),
        }
    })



@app.route("/analyze-audio", methods=["POST"])
def analyze_audio():
    if "file" not in request.files:
        return jsonify({"error": "No audio file uploaded"}), 400

    file = request.files["file"]
    filepath = "temp_audio"
    file.save(filepath)

    # Convert audio → text
    text = audio_to_text(filepath)

    if not text:
        return jsonify({"error": "Could not understand audio"}), 400

    cleaned = preprocess(text)
    vec = vectorizer.transform([cleaned])
    label_idx = int(model.predict(vec)[0])
    proba = model.predict_proba(vec)[0]

    sentiment = LABEL_MAP[label_idx]
    confidence = round(float(proba[label_idx]) * 100, 1)

    return jsonify({
        "recognized_text": text,
        "sentiment": sentiment,
        "confidence": confidence
    })


if __name__ == "__main__":
    app.run(debug=True)