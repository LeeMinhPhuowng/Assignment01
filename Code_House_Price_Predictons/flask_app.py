from flask import Flask, request, render_template, jsonify
import tensorflow as tf
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
import os

app = Flask(__name__)

# 1. Load data and fit Scaler/Encoders to match the training env
print("Loading data and fitting scalers...")
df = pd.read_csv('vietnam_housing_dataset.csv')
df_processed = df.copy()

num_cols = ['Area', 'Frontage', 'Access Road', 'Floors', 'Bedrooms', 'Bathrooms']
for col in num_cols:
    if col in df_processed.columns:
        df_processed[col] = pd.to_numeric(df_processed[col], errors='coerce')
        df_processed[col] = df_processed[col].fillna(df_processed[col].median())

cat_cols = ['House direction', 'Balcony direction', 'Legal status', 'Furniture state']
for col in cat_cols:
    if col in df_processed.columns:
        df_processed[col] = df_processed[col].fillna(df_processed[col].mode()[0])

if 'Address' in df_processed.columns:
    df_processed = df_processed.drop('Address', axis=1)

le_dict = {}
for col in cat_cols:
    if col in df_processed.columns:
        le = LabelEncoder()
        df_processed[col] = le.fit_transform(df_processed[col].astype(str))
        le_dict[col] = le

df_processed = df_processed.dropna(subset=['Price'])
df_processed['Price'] = pd.to_numeric(df_processed['Price'], errors='coerce')
df_processed = df_processed.dropna(subset=['Price'])
df_processed = df_processed.fillna(0)
q = df_processed['Price'].quantile(0.99)
df_processed = df_processed[df_processed['Price'] < q]

X = df_processed.drop('Price', axis=1)
scaler = StandardScaler()
scaler.fit(X)
ordered_cols = X.columns
print("Data scaling ready.")

# 2. Load TFLite Model
interpreter = tf.lite.Interpreter(model_path="mobile_house_price_model.tflite")
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    try:
        area = float(data.get('Area', 50))
        frontage = float(data.get('Frontage', 5))
        access = float(data.get('Access Road', 5))
        floors = float(data.get('Floors', 2))
        bed = float(data.get('Bedrooms', 2))
        bath = float(data.get('Bathrooms', 2))
        
        def encode_cat(col, val):
            le = le_dict.get(col)
            if le is not None:
                if val in le.classes_:
                    return float(le.transform([val])[0])
                else:
                    return 0.0 # fallback
            return 0.0
            
        h_dir = encode_cat('House direction', data.get('House direction', ''))
        b_dir = encode_cat('Balcony direction', data.get('Balcony direction', ''))
        leg = encode_cat('Legal status', data.get('Legal status', ''))
        fur = encode_cat('Furniture state', data.get('Furniture state', ''))
        
        val_map = {
            'Area': area, 'Frontage': frontage, 'Access Road': access, 'Floors': floors,
            'Bedrooms': bed, 'Bathrooms': bath, 'House direction': h_dir,
            'Balcony direction': b_dir, 'Legal status': leg, 'Furniture state': fur
        }
        
        feature_list = [val_map[c] for c in ordered_cols]
        feature_arr = np.array([feature_list], dtype=np.float32)
        
        # Scale
        scaled_features = scaler.transform(feature_arr).astype(np.float32)
        
        # Predict
        interpreter.set_tensor(input_details[0]['index'], scaled_features)
        interpreter.invoke()
        output_data = interpreter.get_tensor(output_details[0]['index'])
        
        predicted_price = float(output_data[0][0])
        return jsonify({'success': True, 'price': round(predicted_price, 2)})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8080, debug=False)
