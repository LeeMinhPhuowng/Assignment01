import pickle
import numpy as np
import pandas as pd
import os
from flask import Flask, request, jsonify, render_template_string

app = Flask(__name__)

# Load model pipeline
script_dir = os.path.dirname(os.path.abspath(__file__))
filename = os.path.join(script_dir, "diabetes.sav")
with open(filename, "rb") as f:
    loaded_model = pickle.load(f)

# HTML UI Template (Glassmorphism Dark Mode)
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="vi">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Hệ thống Dự đoán Nguy cơ Bệnh Tiểu đường</title>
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
            max-width: 900px;
            background: rgba(30, 41, 59, 0.7);
            backdrop-filter: blur(16px);
            border: 1px solid rgba(255, 255, 255, 0.1);
            border-radius: 24px;
            padding: 40px;
            box-shadow: 0 25px 50px -12px rgba(0, 0, 0, 0.5);
        }
        .header {
            text-align: center;
            margin-bottom: 30px;
        }
        .header h1 {
            font-size: 28px;
            font-weight: 700;
            background: linear-gradient(to right, #38bdf8, #818cf8);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 8px;
        }
        .header p { color: #94a3b8; font-size: 14px; }
        .presets {
            display: flex;
            gap: 10px;
            justify-content: center;
            margin-bottom: 25px;
        }
        .btn-preset {
            background: rgba(51, 65, 85, 0.6);
            border: 1px solid rgba(255, 255, 255, 0.1);
            color: #cbd5e1;
            padding: 8px 16px;
            border-radius: 12px;
            cursor: pointer;
            font-size: 13px;
            transition: all 0.2s;
        }
        .btn-preset:hover { background: #3b82f6; color: #fff; border-color: #3b82f6; }
        .grid-inputs {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
            gap: 20px;
            margin-bottom: 30px;
        }
        .input-group {
            background: rgba(15, 23, 42, 0.5);
            padding: 16px;
            border-radius: 16px;
            border: 1px solid rgba(255, 255, 255, 0.05);
        }
        .input-group label {
            display: flex;
            justify-content: space-between;
            font-size: 13px;
            font-weight: 500;
            color: #cbd5e1;
            margin-bottom: 8px;
        }
        .input-group input[type="range"] {
            width: 100%;
            accent-color: #38bdf8;
            cursor: pointer;
        }
        .input-group input[type="number"] {
            width: 70px;
            background: #0f172a;
            border: 1px solid #334155;
            color: #38bdf8;
            border-radius: 8px;
            padding: 4px 8px;
            text-align: center;
            font-weight: 600;
        }
        .btn-submit {
            width: 100%;
            background: linear-gradient(90deg, #0284c7, #4f46e5);
            color: #fff;
            padding: 16px;
            border: none;
            border-radius: 16px;
            font-size: 16px;
            font-weight: 600;
            cursor: pointer;
            transition: transform 0.2s, box-shadow 0.2s;
        }
        .btn-submit:hover {
            transform: translateY(-2px);
            box-shadow: 0 10px 25px -5px rgba(79, 70, 229, 0.4);
        }
        .result-card {
            margin-top: 30px;
            padding: 24px;
            border-radius: 20px;
            background: rgba(15, 23, 42, 0.8);
            border: 1px solid rgba(255, 255, 255, 0.1);
            display: none;
        }
        .risk-header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 16px;
        }
        .risk-badge {
            padding: 6px 16px;
            border-radius: 20px;
            font-weight: 700;
            font-size: 14px;
        }
        .risk-low { background: rgba(34, 197, 94, 0.2); color: #4ade80; border: 1px solid #22c55e; }
        .risk-med { background: rgba(234, 179, 8, 0.2); color: #fde047; border: 1px solid #eab308; }
        .risk-high { background: rgba(239, 68, 68, 0.2); color: #f87171; border: 1px solid #ef4444; }
        .progress-bar {
            width: 100%;
            height: 12px;
            background: #1e293b;
            border-radius: 10px;
            overflow: hidden;
            margin-bottom: 16px;
        }
        .progress-fill {
            height: 100%;
            width: 0%;
            transition: width 0.8s ease-in-out;
        }
        .advice { font-size: 14px; color: #94a3b8; line-height: 1.6; }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>Hệ thống Dự đoán Nguy cơ Bệnh Tiểu đường</h1>
            <p>Phát triển các Hệ thống Thông minh - Assignment 01 | Lê Minh Phương (B23DCCN663)</p>
        </div>

        <div class="presets">
            <button class="btn-preset" onclick="loadPreset('low')">🟢 Mẫu Âm tính (An toàn)</button>
            <button class="btn-preset" onclick="loadPreset('warning')">🟡 Mẫu Cảnh báo (Trung bình)</button>
            <button class="btn-preset" onclick="loadPreset('high')">🔴 Mẫu Dương tính (Nguy cơ cao)</button>
        </div>

        <form id="predictForm">
            <div class="grid-inputs">
                <div class="input-group">
                    <label>Nồng độ Glucose (mg/dL) <input type="number" id="Glucose_num" value="120" min="50" max="250" onchange="sync('Glucose')"></label>
                    <input type="range" id="Glucose" min="50" max="250" value="120" oninput="syncNum('Glucose')">
                </div>
                <div class="input-group">
                    <label>Chỉ số BMI (kg/m²) <input type="number" id="BMI_num" value="25.0" step="0.1" min="15" max="50" onchange="sync('BMI')"></label>
                    <input type="range" id="BMI" min="15" max="50" step="0.1" value="25.0" oninput="syncNum('BMI')">
                </div>
                <div class="input-group">
                    <label>Tuổi bệnh nhân (năm) <input type="number" id="Age_num" value="33" min="21" max="90" onchange="sync('Age')"></label>
                    <input type="range" id="Age" min="21" max="90" value="33" oninput="syncNum('Age')">
                </div>
                <div class="input-group">
                    <label>Số lần mang thai <input type="number" id="Pregnancies_num" value="1" min="0" max="17" onchange="sync('Pregnancies')"></label>
                    <input type="range" id="Pregnancies" min="0" max="17" value="1" oninput="syncNum('Pregnancies')">
                </div>
                <div class="input-group">
                    <label>Huyết áp (mmHg) <input type="number" id="BloodPressure_num" value="70" min="40" max="130" onchange="sync('BloodPressure')"></label>
                    <input type="range" id="BloodPressure" min="40" max="130" value="70" oninput="syncNum('BloodPressure')">
                </div>
                <div class="input-group">
                    <label>Độ dày nếp da (mm) <input type="number" id="SkinThickness_num" value="20" min="5" max="99" onchange="sync('SkinThickness')"></label>
                    <input type="range" id="SkinThickness" min="5" max="99" value="20" oninput="syncNum('SkinThickness')">
                </div>
                <div class="input-group">
                    <label>Nồng độ Insulin (μU/mL) <input type="number" id="Insulin_num" value="79" min="15" max="846" onchange="sync('Insulin')"></label>
                    <input type="range" id="Insulin" min="15" max="846" value="79" oninput="syncNum('Insulin')">
                </div>
                <div class="input-group">
                    <label>Chỉ số di truyền DPF <input type="number" id="DPF_num" value="0.37" step="0.01" min="0.08" max="2.42" onchange="sync('DPF')"></label>
                    <input type="range" id="DPF" min="0.08" max="2.42" step="0.01" value="0.37" oninput="syncNum('DPF')">
                </div>
            </div>

            <button type="submit" class="btn-submit">🔍 Chẩn đoán Nguy cơ Ngay</button>
        </form>

        <div class="result-card" id="resultCard">
            <div class="risk-header">
                <div>
                    <span style="font-size: 14px; color: #94a3b8;">Xác suất Nguy cơ Mắc bệnh:</span>
                    <h2 id="probText" style="font-size: 32px; font-weight: 700; margin-top: 4px;">0.0%</h2>
                </div>
                <span class="risk-badge" id="riskBadge">Âm tính</span>
            </div>

            <div class="progress-bar">
                <div class="progress-fill" id="progressFill"></div>
            </div>

            <div class="advice" id="adviceText"></div>
        </div>
    </div>

    <script>
        function sync(id) {
            document.getElementById(id).value = document.getElementById(id + '_num').value;
        }
        function syncNum(id) {
            document.getElementById(id + '_num').value = document.getElementById(id).value;
        }

        const presets = {
            low: { Glucose: 88, BMI: 21.5, Age: 26, Pregnancies: 0, BloodPressure: 68, SkinThickness: 15, Insulin: 70, DPF: 0.25 },
            warning: { Glucose: 135, BMI: 27.8, Age: 42, Pregnancies: 3, BloodPressure: 78, SkinThickness: 28, Insulin: 120, DPF: 0.52 },
            high: { Glucose: 175, BMI: 34.2, Age: 54, Pregnancies: 5, BloodPressure: 88, SkinThickness: 35, Insulin: 210, DPF: 0.88 }
        };

        function loadPreset(type) {
            const data = presets[type];
            for (let key in data) {
                document.getElementById(key).value = data[key];
                document.getElementById(key + '_num').value = data[key];
            }
        }

        document.getElementById('predictForm').addEventListener('submit', async (e) => {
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

            const res = await fetch('/diabetes/v1/predict', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(payload)
            });

            const data = await res.json();
            const card = document.getElementById('resultCard');
            const probText = document.getElementById('probText');
            const badge = document.getElementById('riskBadge');
            const fill = document.getElementById('progressFill');
            const advice = document.getElementById('adviceText');

            card.style.display = 'block';
            const prob = (data.probability * 100).toFixed(1);
            probText.innerText = prob + '%';
            fill.style.width = prob + '%';

            if (data.prediction === 1) {
                badge.innerText = '🔴 NGUY CƠ CAO (DƯƠNG TÍNH)';
                badge.className = 'risk-badge risk-high';
                fill.style.background = '#ef4444';
                advice.innerHTML = '<strong>Khuyên dùng:</strong> Nồng độ Glucose và BMI vượt ngưỡng an toàn. Khuyến cáo bệnh nhân đến ngay cơ sở y tế gần nhất để làm xét nghiệm chẩn đoán HbA1c và tư vấn chế độ điều trị từ bác sĩ.';
            } else if (prob > 35) {
                badge.innerText = '🟡 CẢNH BÁO (TIỀN TIỂU ĐƯỜNG)';
                badge.className = 'risk-badge risk-med';
                fill.style.background = '#eab308';
                advice.innerHTML = '<strong>Khuyên dùng:</strong> Chỉ số ở mức ranh giới tiền tiểu đường. Nên điều chỉnh chế độ ăn giảm đường tinh chế, tăng cường vận động thể lực ít nhất 30 phút/ngày và theo dõi đường huyết định kỳ.';
            } else {
                badge.innerText = '🟢 ÂM TÍNH (AN TOÀN)';
                badge.className = 'risk-badge risk-low';
                fill.style.background = '#22c55e';
                advice.innerHTML = '<strong>Khuyên dùng:</strong> Các chỉ số sinh hóa nằm trong phạm vi lý tưởng. Khuyên duy trì lối sống lành mạnh, ăn uống cân bằng và khám sức khỏe định kỳ hàng năm.';
            }
        });
    </script>
</body>
</html>
"""

@app.route("/", methods=["GET"])
def home():
    return render_template_string(HTML_TEMPLATE)

@app.route("/diabetes/v1/predict", methods=["POST"])
def predict():
    data = request.json or {}
    
    # Handle inputs for 8 features or 3 features gracefully
    if "Pregnancies" in data:
        features_list = [[
            data.get("Pregnancies", 1),
            data.get("Glucose", 120),
            data.get("BloodPressure", 70),
            data.get("SkinThickness", 20),
            data.get("Insulin", 79),
            data.get("BMI", 25.0),
            data.get("DiabetesPedigreeFunction", 0.37),
            data.get("Age", 33)
        ]]
    else:
        features_list = [[
            data.get("Glucose", 120),
            data.get("BMI", 25.0),
            data.get("Age", 33)
        ]]

    prediction = loaded_model.predict(features_list)
    probs = loaded_model.predict_proba(features_list)
    probability = float(probs[0][1])

    response = {
        "prediction": int(prediction[0]),
        "probability": probability,
        "confidence": str(round(probability * 100, 2)),
        "status": "success"
    }

    return jsonify(response)

if __name__ == "__main__":
    print("=" * 60)
    print("DIABETES PREDICTION WEB SERVICE IS RUNNING!")
    print("Access Web UI: http://localhost:8080/")
    print("API Endpoint: POST http://localhost:8080/diabetes/v1/predict")
    print("=" * 60)
    app.run(host="0.0.0.0", port=8080, debug=False)