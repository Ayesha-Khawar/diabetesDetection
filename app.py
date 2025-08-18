import pickle
from flask import Flask, request, jsonify, render_template
import numpy as np
import pandas as pd

# Initialize Flask app
app = Flask(__name__)

# Load the trained model and scaler
model = pickle.load(open('rf_model.pkl', 'rb'))
scalar = pickle.load(open('scaling.pkl', 'rb'))

@app.route('/')
def home():
    return render_template('Detect.html')

@app.route('/predict_api', methods=['POST'])
def predict_api():
    data = request.json['data']
    print("Received data:", data)

    # Convert input into numpy array
    input_array = np.array(list(data.values())).reshape(1, -1)
    print("Numpy Array:", input_array)

    # Apply scaling
    newData = scalar.transform(input_array)

    # Predict with model
    output = model.predict(newData)
    print("Prediction:", output[0])

    return jsonify(int(output[0]))  # convert numpy int to normal int for JSON


@app.route('/predict', methods=['POST'])
def predict():
    data=[float(x) for x in request.form.values()]
    final_input=scalar.transform(np.array(data).reshape(1,-1))
    print(final_input)
    output=model.predict(final_input)[0]
    # Map 0/1 to human-readable diagnosis
    diagnosis = "Patient Diabetic" if output == 1 else "You are NOT Diabetic"
    return render_template("Detect.html", prediction_text=f"DIAGNOSIS IS: {diagnosis}")

if __name__ == "__main__":
    app.run(debug=True)
