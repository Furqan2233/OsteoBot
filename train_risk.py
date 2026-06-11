"""
Train the symptom-based risk model.
Run this once: python train_risk.py
Creates risk_model.pkl in the same folder.
"""

import numpy as np
import pandas as pd
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

np.random.seed(42)

print("Generating synthetic dataset...")
N = 5000

age = np.random.normal(48, 12, N).clip(30, 80).round().astype(int)
bmi = np.random.normal(28, 4.5, N).clip(17, 45).round(1)
sex_female = np.random.binomial(1, 0.5, N)

knee_pain = ((age - 30) * 0.04 + (bmi - 22) * 0.10
             + np.random.normal(0, 1.5, N)).clip(0, 10).round().astype(int)

pain_norm = knee_pain / 10
morning_stiffness = (np.random.random(N) < (0.15 + 0.55 * pain_norm)).astype(int)
crepitus = (np.random.random(N) < (0.10 + 0.50 * pain_norm)).astype(int)
swelling = (np.random.random(N) < (0.05 + 0.45 * pain_norm)).astype(int)

previous_injury = np.random.binomial(1, 0.18, N)
family_history = np.random.binomial(1, 0.25, N)
physical_job = np.random.binomial(1, 0.30, N)
activity_level = np.random.choice([0, 1, 2, 3], N, p=[0.25, 0.35, 0.25, 0.15])

score = (
    0.04 * (age - 30).clip(min=0)
    + 0.18 * (bmi - 22).clip(min=0)
    + 0.30 * sex_female
    + 0.20 * knee_pain
    + 0.60 * morning_stiffness
    + 0.55 * crepitus
    + 0.50 * swelling
    + 0.70 * previous_injury
    + 0.40 * family_history
    + 0.50 * physical_job
    - 0.15 * activity_level
    + np.random.normal(0, 0.6, N)
)

risk = np.zeros(N, dtype=int)
risk[score >= 2.55] = 1
risk[score >= 3.95] = 2

df = pd.DataFrame({
    'age': age, 'bmi': bmi, 'sex_female': sex_female,
    'knee_pain': knee_pain, 'morning_stiffness': morning_stiffness,
    'crepitus': crepitus, 'swelling': swelling,
    'previous_injury': previous_injury, 'family_history': family_history,
    'physical_job': physical_job, 'activity_level': activity_level,
    'risk': risk,
})

print(f"Generated {len(df)} rows")
print(f"Risk distribution: {df['risk'].value_counts().sort_index().to_dict()}")
print("  0 = Low, 1 = Medium, 2 = High\n")

df.to_csv('risk_data.csv', index=False)

print("Training Random Forest...")
FEATURES = ['age', 'bmi', 'sex_female', 'knee_pain', 'morning_stiffness',
            'crepitus', 'swelling', 'previous_injury', 'family_history',
            'physical_job', 'activity_level']

X = df[FEATURES]
y = df['risk']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = RandomForestClassifier(
    n_estimators=200, max_depth=12, random_state=42, n_jobs=-1
)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print(f"\nTest accuracy: {accuracy_score(y_test, y_pred):.2%}")
print(classification_report(y_test, y_pred,
                            target_names=['Low', 'Medium', 'High']))

with open('risk_model.pkl', 'wb') as f:
    pickle.dump(model, f)

print("Saved risk_model.pkl")
print("Now run: streamlit run app.py")