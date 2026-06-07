from flask import Flask, request, jsonify, render_template
import pickle
import numpy as np
import os

app = Flask(__name__)

BASE = os.path.dirname(os.path.abspath(__file__))

with open(os.path.join(BASE, "model.pkl"), "rb") as f:
    model = pickle.load(f)

with open(os.path.join(BASE, "scaler.pkl"), "rb") as f:
    scaler = pickle.load(f)

with open(os.path.join(BASE, "features.pkl"), "rb") as f:
    feat_data = pickle.load(f)

FEATURES = feat_data["features"]
le_dict  = feat_data["le_dict"]

SEVERITY_MAP = {1: "Fatal", 2: "Serious", 3: "Slight"}


def encode_category(col, value):
    le = le_dict[col]
    if value in le.classes_:
        return int(le.transform([value])[0])
    return int(le.transform([le.classes_[0]])[0])


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()

        speed_limit            = float(data["speed_limit"])
        weather_conditions     = encode_category("weather_conditions",     data["weather_conditions"])
        road_surface_conditions= encode_category("road_surface_conditions",data["road_surface_conditions"])
        light_conditions       = encode_category("light_conditions",       data["light_conditions"])
        road_type              = encode_category("road_type",              data["road_type"])
        number_of_vehicles     = float(data["number_of_vehicles"])
        number_of_casualties   = float(data["number_of_casualties"])

        input_arr = np.array([[
            speed_limit,
            weather_conditions,
            road_surface_conditions,
            light_conditions,
            road_type,
            number_of_vehicles,
            number_of_casualties
        ]])

        input_scaled = scaler.transform(input_arr)

        prediction   = int(model.predict(input_scaled)[0])
        probabilities= model.predict_proba(input_scaled)[0]
        classes      = model.classes_

        confidence = {}
        for cls, prob in zip(classes, probabilities):
            confidence[SEVERITY_MAP[cls]] = round(float(prob) * 100, 2)

        return jsonify({
            "success": True,
            "severity": SEVERITY_MAP[prediction],
            "severity_code": prediction,
            "confidence": confidence
        })

    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 400


if __name__ == "__main__":
    app.run(debug=True)
