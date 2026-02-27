from flask import Flask, render_template, request
import joblib
import numpy as np
import re
from urllib.parse import urlparse
import requests
from bs4 import BeautifulSoup
import socket
import ssl
import whois
import os
import json
from datetime import datetime

app = Flask(__name__)

# --------------------------------------------------
# Load Real Trained Model
# --------------------------------------------------
if not os.path.exists("model/model.pkl"):
    raise Exception("Model not found. Run train_model.py first.")

model = joblib.load("model/model.pkl")

# Load metrics safely
try:
    with open("model/metrics.json") as f:
        metrics = json.load(f)
except:
    metrics = {
        "accuracy": 0,
        "precision": 0,
        "recall": 0,
        "f1": 0
    }

# --------------------------------------------------
# Feature Extraction
# --------------------------------------------------
def extract_features(url):
    parsed = urlparse(url)
    features = []

    features.append(1 if re.search(r'(\d{1,3}\.){3}\d{1,3}', url) else 0)
    features.append(1 if len(url) > 54 else 0)
    features.append(1 if "@" in url else 0)
    features.append(1 if url.count("//") > 1 else 0)
    features.append(1 if "-" in parsed.netloc else 0)
    features.append(1 if parsed.netloc.count('.') > 2 else 0)
    features.append(1 if url.startswith("https") else 0)
    features.append(1 if len(parsed.netloc) > 10 else 0)
    features.append(1 if "login" in url.lower() else 0)

    return features

# --------------------------------------------------
# SSL Check
# --------------------------------------------------
def ssl_check(domain):
    try:
        ctx = ssl.create_default_context()
        with ctx.wrap_socket(socket.socket(), server_hostname=domain) as s:
            s.settimeout(3)
            s.connect((domain, 443))
        return "Valid SSL"
    except:
        return "No/Invalid SSL"

# --------------------------------------------------
# WHOIS Domain Age
# --------------------------------------------------
def whois_age(domain):
    try:
        w = whois.whois(domain)
        creation = w.creation_date

        if isinstance(creation, list):
            creation = creation[0]

        if creation:
            age = (datetime.now() - creation).days // 365
            return f"{age} years old"
        else:
            return "Unknown domain age"
    except:
        return "WHOIS lookup failed"

# --------------------------------------------------
# Content Scan
# --------------------------------------------------
def content_scan(url):
    findings = []
    try:
        r = requests.get(url, timeout=5)
        soup = BeautifulSoup(r.text.lower(), "html.parser")
        text = soup.get_text()

        suspicious = ["free", "win", "urgent", "bonus", "verify", "click"]
        for word in suspicious:
            if word in text:
                findings.append(f"Keyword detected: {word}")

        profiles = [
            a['href'] for a in soup.find_all('a', href=True)
            if "user" in a['href'] or "profile" in a['href']
        ]

        return findings, profiles[:5]

    except:
        return ["Could not scan website"], []

# --------------------------------------------------
# Routes
# --------------------------------------------------

@app.route("/")
def home():
    return render_template("home.html")

@app.route("/about")
def about():
    return render_template("about.html")

@app.route("/analytics")
def analytics():
    total = 0
    phishing = 0
    legitimate = 0

    try:
        with open("analysis_log.json", "r") as f:
            for line in f:
                data = json.loads(line)
                total += 1
                if data["prediction"] == "Phishing":
                    phishing += 1
                else:
                    legitimate += 1
    except:
        pass

    return render_template(
        "analytics.html",
        total=total,
        phishing=phishing,
        legitimate=legitimate
    )

@app.route("/analyze", methods=["GET", "POST"])
def analyze():
    result = None

    if request.method == "POST":
        url = request.form["url"]
        domain = urlparse(url).netloc

        features = np.array([extract_features(url)])
        pred = model.predict(features)[0]
        confidence = round(model.predict_proba(features)[0][pred] * 100, 2)

        fraud_score = confidence if pred == 1 else 100 - confidence

        ssl_status = ssl_check(domain)
        whois_status = whois_age(domain)
        findings, profiles = content_scan(url)

        risk = "LOW"
        if pred == 1 or len(findings) > 2:
            risk = "HIGH"
        elif len(findings) > 0:
            risk = "MEDIUM"

        result = {
            "prediction": "Phishing" if pred == 1 else "Legitimate",
            "confidence": confidence,
            "fraud_score": round(fraud_score, 2),
            "ssl": ssl_status,
            "whois": whois_status,
            "findings": findings,
            "profiles": profiles,
            "risk": risk
        }

        # Log history
        log_data = {
            "url": url,
            "prediction": result["prediction"],
            "risk": result["risk"]
        }

        with open("analysis_log.json", "a") as f:
            f.write(json.dumps(log_data) + "\n")

    return render_template("analyze.html", result=result, metrics=metrics)

# --------------------------------------------------

if __name__ == "__main__":
    app.run(debug=True)
