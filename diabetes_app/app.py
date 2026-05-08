import json
import shutil
import tempfile

from flask import Flask, render_template, request
import h5py
import joblib
import numpy as np
from tensorflow.keras.models import load_model

app = Flask(__name__)

MODEL_PATH = "model/diabetes_ann_model.h5"
SCALER_PATH = "model/scaler.pkl"

FEATURES = [
    {"name": "HighBP", "label": "High BP", "type": "yesno", "risk_when": 1},
    {"name": "HighChol", "label": "High Cholesterol", "type": "yesno", "risk_when": 1},
    {"name": "CholCheck", "label": "Cholesterol Check in Past 5 Years", "type": "yesno", "default": 1},
    {"name": "BMI", "label": "BMI", "type": "number", "step": "0.1", "placeholder": "Example: 28.5"},
    {"name": "Smoker", "label": "Smoker", "type": "yesno", "risk_when": 1},
    {"name": "Stroke", "label": "Stroke", "type": "yesno", "risk_when": 1},
    {"name": "HeartDiseaseorAttack", "label": "Heart Disease or Attack", "type": "yesno", "risk_when": 1},
    {"name": "PhysActivity", "label": "Physical Activity", "type": "yesno", "risk_when": 0, "default": 1},
    {"name": "Fruits", "label": "Fruits Intake", "type": "yesno", "risk_when": 0, "default": 1},
    {"name": "Veggies", "label": "Veggies Intake", "type": "yesno", "risk_when": 0, "default": 1},
    {"name": "HvyAlcoholConsump", "label": "Heavy Alcohol Consumption", "type": "yesno", "risk_when": 1},
    {"name": "AnyHealthcare", "label": "Has Healthcare Access", "type": "yesno", "risk_when": 0, "default": 1},
    {"name": "NoDocbcCost", "label": "Could Not See Doctor Due to Cost", "type": "yesno", "risk_when": 1},
    {"name": "GenHlth", "label": "General Health (1 best, 5 worst)", "type": "number", "min": "1", "max": "5"},
    {"name": "MentHlth", "label": "Poor Mental Health Days", "type": "number", "min": "0", "max": "30"},
    {"name": "PhysHlth", "label": "Poor Physical Health Days", "type": "number", "min": "0", "max": "30"},
    {"name": "DiffWalk", "label": "Difficulty Walking", "type": "yesno", "risk_when": 1},
    {"name": "Sex", "label": "Sex", "type": "sex"},
    {"name": "Age", "label": "Age", "type": "number", "min": "18", "max": "120", "placeholder": "Example: 45"},
    {
        "name": "Education",
        "label": "Education",
        "type": "select",
        "options": [
            {"value": 1, "label": "Never attended school / kindergarten only"},
            {"value": 2, "label": "Grades 1-8"},
            {"value": 3, "label": "Grades 9-11"},
            {"value": 4, "label": "High school graduate or GED"},
            {"value": 5, "label": "Some college or technical school"},
            {"value": 6, "label": "College graduate"},
        ],
    },
    {
        "name": "Income",
        "label": "Income",
        "type": "select",
        "options": [
            {"value": 1, "label": "Less than $10,000"},
            {"value": 2, "label": "$10,000 to $14,999"},
            {"value": 3, "label": "$15,000 to $19,999"},
            {"value": 4, "label": "$20,000 to $24,999"},
            {"value": 5, "label": "$25,000 to $34,999"},
            {"value": 6, "label": "$35,000 to $49,999"},
            {"value": 7, "label": "$50,000 to $74,999"},
            {"value": 8, "label": "$75,000 or more"},
        ],
    },
]


def load_keras_model(path):
    try:
        return load_model(path, compile=False)
    except TypeError:
        patched_path = patch_keras3_h5_config(path)
        return load_model(patched_path, compile=False)


def patch_keras3_h5_config(path):
    temp_file = tempfile.NamedTemporaryFile(suffix=".h5", delete=False)
    temp_file.close()
    shutil.copy2(path, temp_file.name)

    with h5py.File(temp_file.name, "r+") as model_file:
        config = json.loads(model_file.attrs["model_config"])
        for layer in config["config"]["layers"]:
            layer_config = layer.get("config", {})

            if layer["class_name"] == "InputLayer":
                if "batch_shape" in layer_config:
                    layer_config["batch_input_shape"] = layer_config.pop("batch_shape")
                layer_config.pop("optional", None)

            if isinstance(layer_config.get("dtype"), dict):
                layer_config["dtype"] = layer_config["dtype"].get("config", {}).get("name", "float32")

            layer_config.pop("quantization_config", None)

        model_file.attrs.modify("model_config", json.dumps(config).encode("utf-8"))

    return temp_file.name


# Load model and scaler
model = load_keras_model(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)


@app.route("/")
def home():
    return render_template("index.html", features=FEATURES)


def age_to_category(age):
    if age < 25:
        return 1
    if age < 30:
        return 2
    if age < 35:
        return 3
    if age < 40:
        return 4
    if age < 45:
        return 5
    if age < 50:
        return 6
    if age < 55:
        return 7
    if age < 60:
        return 8
    if age < 65:
        return 9
    if age < 70:
        return 10
    if age < 75:
        return 11
    if age < 80:
        return 12
    return 13


def collect_values():
    display_values = {}
    model_values = {}
    for feature in FEATURES:
        name = feature["name"]
        raw_value = request.form.get(name)
        if raw_value in (None, ""):
            raw_value = feature.get("default", 0)
        value = float(raw_value)
        display_values[name] = value
        model_values[name] = age_to_category(value) if name == "Age" else value
    return display_values, model_values


def get_risk_level(probability):
    if probability >= 0.5:
        return "High Diabetes Risk", "danger", "Overall interpretation: Diabetic risk is high based on the entered details."
    if probability >= 0.3:
        return "Moderate Diabetes Risk", "warning", "Overall interpretation: Diabetes risk is moderate, so please review your health factors carefully."
    return "Low Diabetes Risk", "success", "Overall interpretation: Non-diabetic risk range based on the entered details."


def build_explanation(display_values, model_values, risk_level):
    reasons = []
    risk_factors = []
    safe_factors = []
    high_risk_conditions = []
    improvement_tips = []

    if model_values["HighBP"] == 1:
        reasons.append("High blood pressure was selected.")
        risk_factors.append("High blood pressure can increase diabetes risk.")
        improvement_tips.append("Monitor blood pressure and follow medical advice for BP control.")
        high_risk_conditions.append("High BP together with high cholesterol or high BMI can make risk higher.")
    else:
        safe_factors.append("Blood pressure was not marked high.")
    if model_values["HighChol"] == 1:
        reasons.append("High cholesterol was selected.")
        risk_factors.append("High cholesterol was selected.")
        improvement_tips.append("Reduce fried/processed food and review cholesterol with a doctor.")
        high_risk_conditions.append("High cholesterol combined with high BP is a stronger warning sign.")
    else:
        safe_factors.append("High cholesterol was not selected.")
    if model_values["BMI"] >= 30:
        reasons.append(f"BMI is {model_values['BMI']:.1f}, which is in the obese range.")
        risk_factors.append(f"BMI is {model_values['BMI']:.1f}, which is in the obese range.")
        improvement_tips.append("Work toward gradual weight reduction through diet and regular activity.")
        high_risk_conditions.append("BMI 30 or above can become high risk, especially with low activity.")
    elif model_values["BMI"] >= 25:
        reasons.append(f"BMI is {model_values['BMI']:.1f}, which is above the healthy range.")
        risk_factors.append(f"BMI is {model_values['BMI']:.1f}, which is above the healthy range.")
        improvement_tips.append("Aim for a healthier BMI with balanced meals and consistent movement.")
    else:
        safe_factors.append(f"BMI is {model_values['BMI']:.1f}, which is not in the overweight range.")
    if model_values["GenHlth"] >= 4:
        reasons.append("General health was rated low.")
        risk_factors.append("General health was rated poor/fair.")
        improvement_tips.append("Track symptoms and consider a routine health check-up.")
        high_risk_conditions.append("Poor general health with many poor physical health days can raise concern.")
    elif model_values["GenHlth"] <= 2:
        safe_factors.append("General health was rated good.")
    if model_values["PhysActivity"] == 0:
        reasons.append("No regular physical activity was selected.")
        risk_factors.append("No regular physical activity was selected.")
        improvement_tips.append("Add walking, cycling, exercise, or any safe activity most days of the week.")
        high_risk_conditions.append("No physical activity with high BMI can increase risk.")
    else:
        safe_factors.append("Regular physical activity was selected.")
    if model_values["DiffWalk"] == 1:
        reasons.append("Difficulty walking was selected.")
        risk_factors.append("Difficulty walking may indicate reduced mobility or health burden.")
        improvement_tips.append("Choose safe low-impact activity and discuss walking difficulty with a clinician.")
    if model_values["HeartDiseaseorAttack"] == 1:
        reasons.append("Heart disease or heart attack history was selected.")
        risk_factors.append("Heart disease or heart attack history was selected.")
        improvement_tips.append("Keep heart-health follow-ups regular and manage BP, cholesterol, and weight.")
        high_risk_conditions.append("Heart disease history with high BP/high cholesterol can be a high-risk pattern.")
    if model_values["Stroke"] == 1:
        reasons.append("Stroke history was selected.")
        risk_factors.append("Stroke history was selected.")
        improvement_tips.append("Maintain regular medical follow-up for stroke-related risk management.")
    if display_values["Age"] >= 60:
        reasons.append(f"Age {display_values['Age']:.0f} maps to an older model age group.")
        risk_factors.append(f"Age {display_values['Age']:.0f} is in an older age group.")
        high_risk_conditions.append("Older age with BP, cholesterol, or heart history can raise overall risk.")
    elif display_values["Age"] < 45:
        safe_factors.append(f"Age {display_values['Age']:.0f} is in a younger age group for this model.")
    if model_values["AnyHealthcare"] == 0 or model_values["NoDocbcCost"] == 1:
        reasons.append("Healthcare access/cost may be a concern based on the selected values.")
        risk_factors.append("Healthcare access or doctor-cost difficulty was selected.")
        improvement_tips.append("Try to get periodic screening for blood sugar, BP, and cholesterol when possible.")
    if model_values["Smoker"] == 1:
        reasons.append("Smoking was selected.")
        risk_factors.append("Smoking was selected.")
        improvement_tips.append("Reducing or stopping smoking can improve overall metabolic and heart health.")
    else:
        safe_factors.append("Smoking was not selected.")
    if model_values["Fruits"] == 1:
        safe_factors.append("Fruit intake was selected.")
    else:
        risk_factors.append("Fruit intake was not selected.")
        improvement_tips.append("Add whole fruits in appropriate portions instead of sugary snacks.")
    if model_values["Veggies"] == 1:
        safe_factors.append("Vegetable intake was selected.")
    else:
        risk_factors.append("Vegetable intake was not selected.")
        improvement_tips.append("Add more vegetables and fiber-rich foods to daily meals.")
    if model_values["HvyAlcoholConsump"] == 1:
        risk_factors.append("Heavy alcohol consumption was selected.")
        improvement_tips.append("Reduce heavy alcohol intake and seek help if cutting down is difficult.")
    else:
        safe_factors.append("Heavy alcohol consumption was not selected.")
    if model_values["PhysHlth"] >= 15:
        risk_factors.append("Many poor physical health days were entered.")
        improvement_tips.append("Review frequent poor physical health days with a healthcare professional.")
    if model_values["MentHlth"] >= 15:
        risk_factors.append("Many poor mental health days were entered.")
        improvement_tips.append("Prioritize sleep, stress support, and mental health care where available.")

    if not reasons:
        reasons.append(
            "The entered values do not show major risk factors from this form; the model still uses the full learned pattern."
        )

    if risk_level == "Low Diabetes Risk":
        reasons = [
            "The model score is in the low-risk range for the values entered.",
            *reasons[:4],
        ]
    elif risk_level == "Moderate Diabetes Risk":
        reasons = [
            "The model score is above the low-risk range but below the high-risk threshold.",
            *reasons[:5],
        ]
    else:
        reasons = reasons[:6]

    if not risk_factors:
        risk_factors.append("No strong risk-increasing factor was selected from the main form fields.")
    if not safe_factors:
        safe_factors.append("Few protective factors were selected, so improving lifestyle inputs may help.")
    if not high_risk_conditions:
        high_risk_conditions.append("Risk can become high when multiple factors combine, such as high BMI, high BP, high cholesterol, older age, low activity, or heart/stroke history.")
    if not improvement_tips:
        improvement_tips.append("Keep a balanced diet, regular activity, routine screening, and medical follow-up if symptoms or concerns appear.")

    return {
        "reasons": reasons,
        "risk_factors": risk_factors[:6],
        "safe_factors": safe_factors[:6],
        "high_risk_conditions": high_risk_conditions[:5],
        "improvement_tips": list(dict.fromkeys(improvement_tips))[:6],
    }


@app.route("/predict", methods=["POST"])
def predict():
    try:
        display_values, model_values = collect_values()
        features = [model_values[feature["name"]] for feature in FEATURES]

        final_input = np.array(features).reshape(1, -1)
        final_input = scaler.transform(final_input)

        prediction = model.predict(final_input, verbose=0)
        probability = float(prediction[0][0])
        result, risk_class, interpretation = get_risk_level(probability)

        explanation = build_explanation(display_values, model_values, result)

        return render_template(
            "index.html",
            features=FEATURES,
            prediction_text=result,
            risk_class=risk_class,
            interpretation=interpretation,
            probability=round(probability * 100, 2),
            explanation=explanation,
            form_values=display_values,
        )

    except Exception as e:
        return f"Error: {e}"


if __name__ == "__main__":
    app.run(debug=False, use_reloader=False)
