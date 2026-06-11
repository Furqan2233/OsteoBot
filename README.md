# OsteoBot — Knee Osteoarthritis Detection & Prevention

An AI-powered web application for knee osteoarthritis (KOA) risk assessment and prevention, built with Streamlit. Bachelor's capstone project, Middle East College, Muscat, Oman.

## Overview

OsteoBot helps users understand their knee osteoarthritis risk by combining three AI components into a single web application. It analyses symptoms, grades knee X-rays, and provides conversational guidance — all aimed at early detection and prevention.

## Features

- **Symptom-based risk classifier** — a Random Forest model that scores risk (Low / Medium / High) from 11 lifestyle and symptom factors.
- **Knee X-ray severity grading** — a ResNet18 convolutional neural network that grades X-rays on the Kellgren-Lawrence scale (Grade 0–4).
- **AI chatbot** — a large language model (via OpenRouter) that answers KOA questions, with an offline rule-based fallback for reliability.
- **Interactive visual dashboard** — risk and severity progression indicators, BMI gauge, risk-trend sparkline, and assessment history.
- **Admin panel** — user management, system statistics, ML model status, educational content management, and database backup.
- **Learn section** — curated educational videos and articles, managed by the admin.

## Setup

1. Install the dependencies:

   ```
   pip install streamlit torch torchvision scikit-learn pandas pillow openai bcrypt
   ```

2. Create a file at `.streamlit/secrets.toml` and add your OpenRouter API key:

   ```
   OPENROUTER_API_KEY = "your-key-here"
   ```

   (The chatbot falls back to offline rule-based responses if no key is provided.)

3. Run the application:

   ```
   streamlit run app.py
   ```

## Default Admin Login

- Username: `admin`
- Password: `admin123`

## Project Structure

```
OsteoBot/
├── app.py              # Main Streamlit application
├── risk_model.pkl      # Trained Random Forest model
├── xray_model.pth      # Trained ResNet18 model
├── classes.txt         # KL grade class labels
├── logo.png            # Application logo
├── users.json          # User accounts (auto-created)
├── education.json      # Educational content (auto-created)
└── .streamlit/
    └── secrets.toml    # API key (not committed)
```

## Tech Stack

Python · Streamlit · PyTorch · scikit-learn · pandas · OpenRouter API · bcrypt

## Security

- Passwords hashed with bcrypt (salted).
- Per-account login rate limiting (3 attempts, then a 30-second lockout).
- Authentication required for all assessment features.
- Role-based access control (admin vs. user).

## Disclaimer

This application is for educational and awareness purposes only. It is **not** a substitute for professional medical diagnosis or advice. Always consult a qualified healthcare provider regarding any medical concerns.
