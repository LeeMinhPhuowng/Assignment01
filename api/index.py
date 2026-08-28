import os
import pickle
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify, render_template_string

app = Flask(__name__)

# Helper to resolve model paths dynamically for local and Vercel environments
def find_model_file(*path_segments):
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    candidates = [
        os.path.join(base_dir, *path_segments),
        os.path.join(os.getcwd(), *path_segments),
        os.path.join(os.path.dirname(__file__), *path_segments),
        os.path.join(os.path.dirname(__file__), "..", *path_segments),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    return os.path.join(base_dir, *path_segments)

diab_model_path = find_model_file('Code_Diabetes', 'diabetes.sav')
house_model_path = find_model_file('Code_House_Price_Predictons', 'house_price_model.pkl')
house_scaler_path = find_model_file('Code_House_Price_Predictons', 'scaler.pkl')

# Load models
diab_model = None
house_model = None
house_scaler = None

try:
    if os.path.exists(diab_model_path):
        with open(diab_model_path, 'rb') as f:
            diab_model = pickle.load(f)
    else:
        print("Diab model path does not exist:", diab_model_path)
except Exception as e:
    print("Diab model load err:", e)

try:
    if os.path.exists(house_model_path):
        with open(house_model_path, 'rb') as f:
            house_model = pickle.load(f)
    if os.path.exists(house_scaler_path):
        with open(house_scaler_path, 'rb') as f:
            house_scaler = pickle.load(f)
except Exception as e:
    print("House model load err:", e)

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="vi">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Hệ thống Thông minh AI: Diabetes & House Price</title>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap" rel="stylesheet">
    <style>
        * { box-sizing: border-box; margin: 0; padding: 0; font-family: 'Inter', sans-serif; }
        body {
            background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 50%, #0f172a 100%);
            color: #f8fafc;
            min-height: 100vh;
            display: flex;
            justify-content: center;
            align-items: center;
            padding: 20px;
        }
        .container {
            width: 100%;
            max-width: 950px;
            background: rgba(30, 41, 59, 0.75);
            backdrop-filter: blur(20px);
            border: 1px solid rgba(255, 255, 255, 0.1);
            border-radius: 24px;
            padding: 35px;
            box-shadow: 0 25px 50px -12px rgba(0, 0, 0, 0.5);
        }
        .header { text-align: center; margin-bottom: 25px; }
        .header h1 {
            font-size: 26px; font-weight: 700;
            background: linear-gradient(to right, #38bdf8, #818cf8);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 6px;
        }
        .header p { color: #94a3b8; font-size: 13px; }
        .nav-tabs {
            display: flex; justify-content: center; gap: 15px; margin-bottom: 30px;
            border-bottom: 1px solid rgba(255, 255, 255, 0.1); padding-bottom: 15px;
        }
        .tab-btn {
            background: rgba(51, 65, 85, 0.5); border: 1px solid rgba(255, 255, 255, 0.1);
            color: #94a3b8; padding: 10px 24px; border-radius: 14px; cursor: pointer;
            font-size: 14px; font-weight: 600; transition: all 0.3s;
        }
        .tab-btn.active { background: #3b82f6; color: #fff; border-color: #3b82f6; box-shadow: 0 4px 14px rgba(59, 130, 246, 0.4); }
        .tab-content { display: none; }
        .tab-content.active { display: block; }
        .grid-inputs {
            display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
            gap: 16px; margin-bottom: 25px;
        }
        .input-group {
            background: rgba(15, 23, 42, 0.5); padding: 14px; border-radius: 14px;
            border: 1px solid rgba(255, 255, 255, 0.05);
        }
        .input-group label { display: block; font-size: 12px; font-weight: 500; color: #cbd5e1; margin-bottom: 6px; }
        .input-group input, .input-group select {
            width: 100%; background: #0f172a; border: 1px solid #334155;
            color: #38bdf8; border-radius: 8px; padding: 8px; font-size: 13px; font-weight: 600;
        }
        .btn-submit {
            width: 100%; background: linear-gradient(90deg, #0284c7, #4f46e5); color: #fff;
            padding: 14px; border: none; border-radius: 14px; font-size: 15px; font-weight: 600;
            cursor: pointer; transition: transform 0.2s;
        }
        .btn-submit:hover { transform: translateY(-2px); }
        .result-card {
            margin-top: 25px; padding: 20px; border-radius: 16px;
            background: rgba(15, 23, 42, 0.85); border: 1px solid rgba(255, 255, 255, 0.1);
            display: none;
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>Hệ thống AI Chẩn đoán Y tế & Định giá Bất động sản</h1>
            <p>Assignment 01 | Lê Minh Phương (B23DCCN663) | Deployed on Vercel</p>
        </div>

        <div class="nav-tabs">
            <button class="tab-btn active" onclick="switchTab('diabetes')">🩺 Chẩn đoán Bệnh Tiểu đường</button>
            <button class="tab-btn" onclick="switchTab('house')">🏠 Dự báo Giá nhà Việt Nam</button>
        </div>

        <!-- TAB 1: DIABETES -->
        <div id="diabetes" class="tab-content active">
            <form id="diabForm">
                <div class="grid-inputs">
                    <div class="input-group"><label>Glucose (mg/dL)</label><input type="number" id="Glucose" value="120"></div>
                    <div class="input-group"><label>Chỉ số BMI (kg/m²)</label><input type="number" id="BMI" step="0.1" value="25.0"></div>
                    <div class="input-group"><label>Tuổi bệnh nhân</label><input type="number" id="Age" value="33"></div>
                    <div class="input-group"><label>Số lần mang thai</label><input type="number" id="Pregnancies" value="1"></div>
                    <div class="input-group"><label>Huyết áp (mmHg)</label><input type="number" id="BloodPressure" value="70"></div>
                    <div class="input-group"><label>Nếp gấp da (mm)</label><input type="number" id="SkinThickness" value="20"></div>
                    <div class="input-group"><label>Insulin (μU/mL)</label><input type="number" id="Insulin" value="79"></div>
                    <div class="input-group"><label>Chỉ số di truyền DPF</label><input type="number" id="DPF" step="0.01" value="0.37"></div>
                </div>
                <button type="submit" class="btn-submit">🔍 Chẩn đoán Nguy cơ Tiểu đường</button>
            </form>
            <div class="result-card" id="diabResult"></div>
        </div>

        <!-- TAB 2: HOUSE PRICE -->
        <div id="house" class="tab-content">
            <form id="houseForm">
                <div class="grid-inputs">
                    <div class="input-group"><label>Diện tích (m²)</label><input type="number" id="Area" value="85"></div>
                    <div class="input-group"><label>Mặt tiền (m)</label><input type="number" id="Frontage" value="5"></div>
                    <div class="input-group"><label>Đường vào (m)</label><input type="number" id="AccessRoad" value="6"></div>
                    <div class="input-group"><label>Số tầng</label><input type="number" id="Floors" value="4"></div>
                    <div class="input-group"><label>Phòng ngủ</label><input type="number" id="Bedrooms" value="4"></div>
                    <div class="input-group"><label>Phòng tắm</label><input type="number" id="Bathrooms" value="4"></div>
                </div>
                <button type="submit" class="btn-submit">💰 Dự báo Giá Bất động sản</button>
            </form>
            <div class="result-card" id="houseResult"></div>
        </div>
    </div>

    <script>
        function switchTab(tab) {
            document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
            document.querySelectorAll('.tab-content').forEach(c => c.classList.remove('active'));
            event.target.classList.add('active');
            document.getElementById(tab).classList.add('active');
        }

        document.getElementById('diabForm').addEventListener('submit', async (e) => {
            e.preventDefault();
            const payload = {
                Glucose: parseFloat(document.getElementById('Glucose').value),
                BMI: parseFloat(document.getElementById('BMI').value),
                Age: parseFloat(document.getElementById('Age').value),
                Pregnancies: parseFloat(document.getElementById('Pregnancies').value),
                BloodPressure: parseFloat(document.getElementById('BloodPressure').value),
                SkinThickness: parseFloat(document.getElementById('SkinThickness').value),
                Insulin: parseFloat(document.getElementById('Insulin').value),
                DiabetesPedigreeFunction: parseFloat(document.getElementById('DPF').value)
            };
            const card = document.getElementById('diabResult');
            card.style.display = 'block';
            try {
                const res = await fetch('/api/diabetes', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) });
                const data = await res.json();
                if (!res.ok || data.error || data.probability === undefined) {
                    card.innerHTML = `<h3 style="color:#ef4444; margin-bottom:8px;">❌ Lỗi Chẩn đoán:</h3><p style="color:#f87171;">${data.error || 'Không thể tải được mô hình hoặc tính toán kết quả.'}</p>`;
                    return;
                }
                const prob = (data.probability * 100).toFixed(1);
                card.innerHTML = `<h3 style="color:#38bdf8; margin-bottom:8px;">Kết quả Chẩn đoán:</h3><p>Xác suất Nguy cơ: <strong style="color:${data.prediction === 1 ? '#f87171' : '#4ade80'};">${prob}%</strong> | Trạng thái: <strong>${data.prediction === 1 ? '🔴 DƯƠNG TÍNH / NGUY CƠ CAO' : '🟢 ÂM TÍNH / AN TOÀN'}</strong></p>`;
            } catch (err) {
                card.innerHTML = `<h3 style="color:#ef4444; margin-bottom:8px;">❌ Lỗi Kết nối:</h3><p style="color:#f87171;">${err.message}</p>`;
            }
        });

        document.getElementById('houseForm').addEventListener('submit', async (e) => {
            e.preventDefault();
            const payload = {
                Area: parseFloat(document.getElementById('Area').value),
                Frontage: parseFloat(document.getElementById('Frontage').value),
                'Access Road': parseFloat(document.getElementById('AccessRoad').value),
                Floors: parseFloat(document.getElementById('Floors').value),
                Bedrooms: parseFloat(document.getElementById('Bedrooms').value),
                Bathrooms: parseFloat(document.getElementById('Bathrooms').value)
            };
            const card = document.getElementById('houseResult');
            card.style.display = 'block';
            try {
                const res = await fetch('/api/house-price', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) });
                const data = await res.json();
                if (!res.ok || data.error || data.prediction === undefined) {
                    card.innerHTML = `<h3 style="color:#ef4444; margin-bottom:8px;">❌ Lỗi Định giá:</h3><p style="color:#f87171;">${data.error || 'Không thể tải được mô hình hoặc tính toán kết quả.'}</p>`;
                    return;
                }
                card.innerHTML = `<h3 style="color:#38bdf8; margin-bottom:8px;">Kết quả Định giá:</h3><p>Giá dự báo: <strong style="font-size:22px; color:#4ade80;">${data.prediction.toFixed(2)} Tỷ VNĐ</strong> | Đơn giá: <strong>${data.unit_price.toFixed(1)} Triệu/m²</strong></p>`;
            } catch (err) {
                card.innerHTML = `<h3 style="color:#ef4444; margin-bottom:8px;">❌ Lỗi Kết nối:</h3><p style="color:#f87171;">${err.message}</p>`;
            }
        });
    </script>
</body>
</html>
"""

@app.route("/", methods=["GET"])
def home():
    return render_template_string(HTML_TEMPLATE)

@app.route("/api/diabetes", methods=["POST"])
def predict_diabetes():
    data = request.json or {}
    if diab_model is None:
        return jsonify({"error": "Model not loaded"}), 500
    
    features = [[
        data.get("Pregnancies", 1),
        data.get("Glucose", 120),
        data.get("BloodPressure", 70),
        data.get("SkinThickness", 20),
        data.get("Insulin", 79),
        data.get("BMI", 25.0),
        data.get("DiabetesPedigreeFunction", 0.37),
        data.get("Age", 33)
    ]]
    pred = int(diab_model.predict(features)[0])
    prob = float(diab_model.predict_proba(features)[0][1])
    return jsonify({"prediction": pred, "probability": prob, "status": "success"})

@app.route("/api/house-price", methods=["POST"])
def predict_house():
    data = request.json or {}
    if house_model is None:
        return jsonify({"error": "Model not loaded"}), 500
    
    area = data.get("Area", 85.0)
    features = [[
        area,
        data.get("Frontage", 5.0),
        data.get("Access Road", 6.0),
        data.get("Floors", 4.0),
        data.get("Bedrooms", 4.0),
        data.get("Bathrooms", 4.0),
        0, 0, 0, 0
    ]]
    
    if house_scaler is not None:
        features_scaled = house_scaler.transform(features)
    else:
        features_scaled = features
        
    pred = float(house_model.predict(features_scaled)[0])
    unit_price = (pred * 1000.0) / area if area > 0 else 0.0
    return jsonify({"prediction": pred, "unit_price": unit_price, "status": "success"})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8080, debug=False)
