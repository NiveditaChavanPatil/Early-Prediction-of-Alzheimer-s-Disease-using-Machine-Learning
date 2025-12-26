from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load trained model
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    # Get form data
    cystatin_c = float(request.form["cystatin_c"])
    mmp10 = float(request.form["mmp10"])
    tau = float(request.form["tau"])

    # Prepare input for model
    input_data = np.array([[cystatin_c, mmp10, tau]])

    # Prediction
    prediction = model.predict(input_data)[0]

    if prediction == 1:
        result = "⚠️ Early Signs of Alzheimer's Detected"
    else:
        result = "✅ No Alzheimer’s Detected"

    return render_template("index.html", prediction_text=result)

if __name__ == "__main__":
    app.run(debug=True)

