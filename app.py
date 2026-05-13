from flask import Flask, request, jsonify, render_template
import joblib
import numpy as np
import pandas as pd
import os

app = Flask(__name__)

# Load model, scaler, dan kolom
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model = joblib.load(os.path.join(BASE_DIR, 'spotify_churn_model.pkl'))
scaler = joblib.load(os.path.join(BASE_DIR, 'spotify_scaler.pkl'))
model_columns = joblib.load(os.path.join(BASE_DIR, 'model_columns.pkl'))

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()

        # Ambil input dari request
        age                  = float(data['age'])
        listening_time       = float(data['listening_time'])
        songs_played_per_day = float(data['songs_played_per_day'])
        skip_rate            = float(data['skip_rate'])
        ads_listened_per_week= float(data['ads_listened_per_week'])
        offline_listening = float(data['offline_listening'])
        gender               = data['gender']           # 'Male' / 'Female'
        country              = data['country']
        subscription_type    = data['subscription_type']
        device_type          = data['device_type']
       

        # Buat dataframe kosong sesuai model_columns
        input_df = pd.DataFrame(columns=model_columns)
        input_df.loc[0] = 0  # isi default 0

        # Isi fitur numerik
        if 'age' in input_df.columns:
            input_df.at[0, 'age'] = age
        if 'listening_time' in input_df.columns:
            input_df.at[0, 'listening_time'] = listening_time
        if 'songs_played_per_day' in input_df.columns:
            input_df.at[0, 'songs_played_per_day'] = songs_played_per_day
        if 'skip_rate' in input_df.columns:
            input_df.at[0, 'skip_rate'] = skip_rate
        if 'ads_listened_per_week' in input_df.columns:
            input_df.at[0, 'ads_listened_per_week'] = ads_listened_per_week
        if 'offline_listening' in input_df.columns:
            input_df.at[0, 'offline_listening'] = offline_listening

        # Isi fitur kategorikal (one-hot encoded)
        for col in model_columns:
            if col == f'gender_{gender}':
                input_df.at[0, col] = 1
            if col == f'country_{country}':
                input_df.at[0, col] = 1
            if col == f'subscription_type_{subscription_type}':
                input_df.at[0, col] = 1
            if col == f'device_type_{device_type}':
                input_df.at[0, col] = 1
        

        input_df = input_df.astype(float)

        # Scale
        input_scaled = scaler.transform(input_df)
        
        input_scaled = scaler.transform(input_df)

# DEBUG
        print("Input ke model:")
        print(input_df.to_string())
        print("\nProba:", model.predict_proba(input_scaled)[0][1])
        
        # DEBUG — hapus setelah selesai testing
        print("Input ke model:")
        print(input_df.to_string())
        print("\nSetelah scaling:")
        print(input_scaled)
        print("\nProba:", model.predict_proba(input_scaled)[0][1])


        # Predict dengan threshold 0.35
        proba = model.predict_proba(input_scaled)[0][1]
        threshold = 0.35
        prediction = 1 if proba >= threshold else 0

        return jsonify({
            'prediction': int(prediction),
            'probability': round(float(proba) * 100, 2),
            'status': 'Churn' if prediction == 1 else 'Stay'
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)
