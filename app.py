from flask import Flask, render_template, request
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

app = Flask(__name__)

# Load trained model
model = pickle.load(open("model.pkl", "rb"))

# Load dataset
df = pd.read_csv("creditcard.csv")

# Create Pie Chart
fraud_counts = df["Class"].value_counts()

plt.figure(figsize=(6,6))

labels = ["Normal", "Fraud"]
sizes = fraud_counts.values

colors = ["#38bdf8", "#ef4444"]

plt.pie(
    sizes,
    labels=labels,
    colors=colors,
    autopct='%1.2f%%',
    startangle=90
)

plt.title("Fraud Transaction Distribution")

plt.savefig("static/fraud_graph.png")

# Home Route
@app.route("/", methods=["GET", "POST"])
def home():

    prediction = ""
    probability = ""

    if request.method == "POST":

        # Get amount
        amount = float(request.form["amount"])

        # Get time input
        time_input = request.form["time"]

        # Convert time format (Example: 6:30)
        hours, minutes = map(int, time_input.split(":"))

        total_minutes = hours * 60 + minutes

        # Create feature array
        features = np.zeros((1, 30))

        # Add time and amount
        features[0][0] = total_minutes
        features[0][29] = amount

        # AI Prediction
        result = model.predict(features)

        prob = model.predict_proba(features)[0][1] * 100

        # Custom fraud logic
        if amount > 3000 or total_minutes < 60:

            prediction = "⚠️ Fraud Transaction Detected"

            prob = max(prob, 85)

        else:

            prediction = "✅ Legitimate Transaction"

            prob = min(prob, 15)

        probability = f"{prob:.2f}%"

    return render_template(
        "index.html",
        prediction=prediction,
        probability=probability
    )

if __name__ == "__main__":
    app.run(debug=True)