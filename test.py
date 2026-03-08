import flask 
import pandas as pd
from keras.models import load_model
from flask import request, jsonify
from sklearn.preprocessing import StandardScaler
import joblib

chart_df = pd.read_csv('C:\\Users\\Mili\\Desktop\\HackTJ_2026_CSNM\\fake_patients_past_charts.csv')
model = load_model("C:\\Users\\Mili\\Desktop\\HackTJ_2026_CSNM\\heart_disease_id.h5")
scaler = joblib.load("C:\\Users\\Mili\\Desktop\\HackTJ_2026_CSNM\\scaler.pkl")

app = flask.Flask(__name__)

def load_keras_model():
    global model
    model_path = "C:\\Users\\Mili\\Desktop\\HackTJ_2026_CSNM\\heart_disease_id.h5" 
    model = load_model(model_path)

@app.route('/')
def home():
    return flask.render_template("index_1.html")
@app.route('/get_patient/<name>')
def get_patient(name): # function that gets the patient, taking their name as the input
    # Search for the patient (case-insensitive)
    patient_data = chart_df[chart_df['Name'].str.contains(name, case=False, na=False)] # allows you to search by last name or first name for the patient name
    
    if not patient_data.empty:
        return flask.jsonify(patient_data.iloc[0].to_dict())
    else:
        return flask.jsonify({"error": "Patient not found"}), 404
from flask import Flask, request, jsonify

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    processed_data = [[
            float(data.get('age', 0)),
            1 if data.get('sex', '').lower() == 'm' else 0,
            int(data.get('chestpain', 0)),
            float(data.get('bp', 0)),
            float(data.get('cholesterol', 0)),
            1 if data.get('bloodsugar', '').lower() == 'yes' else 0,
            int(data.get('ecg', 0)),
            float(data.get('maxheart', 0)),
            1 if data.get('angina', '').lower() == 'yes' else 0,
            float(data.get('oldpeak', 0)),
            int(data.get('stslope', 0)),
            int(data.get('vessels', 0)),
            int(data.get('thal', 0))
        ]]
        
    data_scaled = scaler.transform(processed_data)
    prediction = model.predict(data_scaled)
    probability = float(prediction[0][0])
    
    status = "Likely" if probability > 0.5 else "Unlikely"
    return jsonify(f"Heart disease is {status} ({round(probability * 100, 2)}% confidence)")
        
if __name__ == '__main__':
    app.run(debug=True)

