from flask import Flask, request, jsonify
import pickle
import numpy as np

app = Flask(__name__)

model = pickle.load(open("firecracker_xgboost.pkl", "rb"))

@app.route("/")
def home():
    return "Firecracker Explosion Prediction API Running"

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()

    features = np.array([[  
        data["MQ2_Gas_ppm"],
        data["Temperature_C"],
        data["Humidity"],
        data["Pressure_hPa"]
    ]])

    prediction = model.predict(features)[0]

    return jsonify({"fire": int(prediction)})

if __name__ == "__main__":
    app.run()
