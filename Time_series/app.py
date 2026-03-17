from flask import Flask, request, jsonify, render_template_string
import numpy as np
from collections import deque
import joblib
import json
import torch
import torch.nn as nn
from datetime import datetime
import pandas as pd
import io

app = Flask(__name__)

# Global variables
input_history = deque(maxlen=20)
model = None
preprocessor = None
y_scaler = None
model_config = None

# Feature columns
NUMERICAL_FEATURES = [
    'duration.s', 'peak.c/s', 'total.counts', 'x.pos.asec', 
    'y.pos.asec', 'radial', 'active.region.ar', 'energy.kev.i', 'energy.kev.f'
]
CATEGORICAL_FEATURES = [
    'energy.kev', 'flag.1', 'flag.2', 'flag.3', 'flag.4', 'flag.5'
]
ALL_FEATURES = NUMERICAL_FEATURES + CATEGORICAL_FEATURES

# PyTorch LSTM Model
class LSTMRegressor(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size):
        super(LSTMRegressor, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=0.2)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        device = x.device
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(device)
        lstm_out, _ = self.lstm(x, (h0, c0))
        last_time_step_out = lstm_out[:, -1, :]
        out = self.fc(last_time_step_out)
        return out

# HTML Template with File Upload
HTML_TEMPLATE = '''
<!DOCTYPE html>
<html>
<head>
    <title>Solar Flare LSTM Predictor</title>
    <style>
        body { font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; max-width: 1400px; margin: 0 auto; padding: 20px; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); min-height: 100vh; }
        .container { background-color: white; padding: 30px; border-radius: 15px; box-shadow: 0 10px 30px rgba(0,0,0,0.3); }
        h1 { color: #333; text-align: center; margin-bottom: 10px; }
        .subtitle { text-align: center; color: #666; margin-bottom: 30px; font-style: italic; }
        .section-card { border: 1px solid #eee; border-radius: 10px; padding: 20px; margin-bottom: 25px; background: #f9f9f9; }
        .section-title { color: #667eea; border-bottom: 2px solid #667eea; padding-bottom: 10px; margin-bottom: 15px; font-weight: bold; font-size: 1.2em; }
        
        /* File Upload Styles */
        .file-upload-area { border: 2px dashed #667eea; border-radius: 10px; padding: 30px; text-align: center; background: white; transition: all 0.3s; cursor: pointer; }
        .file-upload-area:hover { background: #f0f4ff; border-color: #764ba2; }
        .file-input { display: none; }
        .upload-icon { font-size: 40px; color: #667eea; margin-bottom: 10px; }
        
        .form-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 15px; }
        .form-group { display: flex; flex-direction: column; }
        label { font-weight: 600; margin-bottom: 5px; color: #555; font-size: 13px; }
        input, select { padding: 10px; border: 2px solid #e0e0e0; border-radius: 6px; font-size: 14px; }
        
        .button-group { display: flex; justify-content: center; gap: 15px; margin-top: 20px; }
        button { padding: 12px 30px; border: none; border-radius: 8px; cursor: pointer; font-size: 16px; font-weight: 600; transition: all 0.3s; color: white; }
        .predict-btn { background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); }
        .clear-btn { background-color: #f44336; }
        
        .result-box { margin-top: 25px; padding: 20px; border-radius: 10px; display: none; text-align: center; }
        .result-success { background: linear-gradient(135deg, #667eea15 0%, #764ba215 100%); border-left: 4px solid #667eea; }
        .result-error { background-color: #ffebee; border-left: 4px solid #f44336; }
        .result-value { font-size: 32px; font-weight: bold; color: #667eea; margin: 15px 0; }
        
        .history-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(250px, 1fr)); gap: 10px; margin-top: 15px; }
        .history-item { padding: 10px; background: white; border-radius: 6px; border-left: 3px solid #667eea; font-size: 12px; box-shadow: 0 2px 5px rgba(0,0,0,0.05); }
        
        .tabs { display: flex; gap: 10px; margin-bottom: 20px; border-bottom: 1px solid #ddd; padding-bottom: 10px; }
        .tab { padding: 10px 20px; cursor: pointer; border-radius: 5px; font-weight: 600; color: #666; }
        .tab.active { background: #667eea; color: white; }
        .tab-content { display: none; }
        .tab-content.active { display: block; }
    </style>
</head>
<body>
    <div class="container">
        <h1>🌟 Solar Flare Time Predictor</h1>
        <p class="subtitle">LSTM-based prediction using sequence of 20 events</p>
        
        <div id="status" style="text-align: center; margin-bottom: 20px; padding: 10px; border-radius: 5px;"></div>

        <div class="tabs">
            <div class="tab active" onclick="switchTab('upload')">📂 Upload Excel/CSV</div>
            <div class="tab" onclick="switchTab('manual')">✍️ Manual Entry</div>
        </div>

        <!-- TAB 1: FILE UPLOAD -->
        <div id="upload" class="tab-content active">
            <div class="section-card">
                <div class="file-upload-area" onclick="document.getElementById('fileInput').click()">
                    <div class="upload-icon">📄</div>
                    <h3>Click to Upload Excel or CSV</h3>
                    <p style="color: #888; font-size: 0.9em;">Supports .xlsx, .xls, .csv</p>
                    <p style="color: #666; margin-top: 10px;">The app will automatically read the last 20 events and predict.</p>
                </div>
                <input type="file" id="fileInput" class="file-input" accept=".csv, .xlsx, .xls" onchange="handleFileUpload(this)">
            </div>
        </div>

        <!-- TAB 2: MANUAL FORM -->
        <div id="manual" class="tab-content">
            <div class="section-card">
                <button type="button" onclick="fillExample()" style="background:#2196F3; font-size:12px; padding:5px 10px; float:right;">Auto-Fill Example</button>
                <div class="section-title">Manual Data Entry</div>
                <form id="predictionForm">
                    <div class="form-grid">
                        <!-- Numerical -->
                        <div class="form-group"><label>Duration (s)</label><input type="number" name="duration.s" step="any" required></div>
                        <div class="form-group"><label>Peak (c/s)</label><input type="number" name="peak.c/s" step="any" required></div>
                        <div class="form-group"><label>Total Counts</label><input type="number" name="total.counts" step="any" required></div>
                        <div class="form-group"><label>X Pos</label><input type="number" name="x.pos.asec" step="any" required></div>
                        <div class="form-group"><label>Y Pos</label><input type="number" name="y.pos.asec" step="any" required></div>
                        <div class="form-group"><label>Radial</label><input type="number" name="radial" step="any" required></div>
                        <div class="form-group"><label>AR</label><input type="number" name="active.region.ar" step="any" required></div>
                        <div class="form-group"><label>Energy (i)</label><input type="number" name="energy.kev.i" step="any" required></div>
                        <div class="form-group"><label>Energy (f)</label><input type="number" name="energy.kev.f" step="any" required></div>
                        <!-- Categorical -->
                        <div class="form-group"><label>Energy Range</label><input type="text" name="energy.kev" required></div>
                        <div class="form-group"><label>Flag 1</label><input type="text" name="flag.1" required></div>
                        <div class="form-group"><label>Flag 2</label><input type="text" name="flag.2"></div>
                        <div class="form-group"><label>Flag 3</label><input type="text" name="flag.3"></div>
                        <div class="form-group"><label>Flag 4</label><input type="text" name="flag.4"></div>
                        <div class="form-group"><label>Flag 5</label><input type="text" name="flag.5"></div>
                    </div>
                    <div class="button-group">
                        <button type="submit" class="predict-btn">Add & Predict</button>
                        <button type="button" class="clear-btn" onclick="clearHistory()">Clear All</button>
                    </div>
                </form>
            </div>
        </div>

        <!-- RESULTS SECTION -->
        <div id="result" class="result-box"></div>

        <!-- HISTORY SECTION -->
        <div class="section-card" style="background: #eef2f7;">
            <div class="section-title">📜 Data Sequence (Last 20 Events)</div>
            <div id="historyList" class="history-grid"></div>
        </div>
    </div>

    <script>
        function switchTab(tabId) {
            document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
            document.querySelectorAll('.tab-content').forEach(c => c.classList.remove('active'));
            // Find the specific tab element by checking text content or index (simple logic here)
            if(tabId === 'upload') document.querySelector('.tab:nth-child(1)').classList.add('active');
            else document.querySelector('.tab:nth-child(2)').classList.add('active');
            
            document.getElementById(tabId).classList.add('active');
        }

        async function handleFileUpload(input) {
            const file = input.files[0];
            if (!file) return;

            const formData = new FormData();
            formData.append('file', file);

            // Show loading state
            const resultDiv = document.getElementById('result');
            resultDiv.style.display = 'block';
            resultDiv.className = 'result-success';
            resultDiv.innerHTML = '⏳ Processing file and predicting...';

            try {
                const response = await fetch('/upload_predict', {
                    method: 'POST',
                    body: formData
                });
                const result = await response.json();
                displayResult(result);
            } catch (error) {
                displayError(error.message);
            }
            // Reset input
            input.value = '';
        }

        document.getElementById('predictionForm').addEventListener('submit', async (e) => {
            e.preventDefault();
            const formData = new FormData(e.target);
            const data = {};
            formData.forEach((value, key) => data[key] = value);
            
            try {
                const response = await fetch('/predict', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify(data)
                });
                const result = await response.json();
                displayResult(result);
            } catch (error) {
                displayError(error.message);
            }
        });

        function displayResult(result) {
            const resultDiv = document.getElementById('result');
            if (result.error) {
                displayError(result.error);
                return;
            }
            resultDiv.className = 'result-success';
            resultDiv.style.display = 'block';
            resultDiv.innerHTML = `
                <div style="font-size:14px; color:#666; margin-bottom:10px;">Predicted time until next flare:</div>
                <div class="result-value">${result.prediction_hours.toFixed(2)} Hours</div>
                <div style="font-size:16px;">(${result.prediction_seconds.toFixed(0)} seconds)</div>
            `;
            updateHistory();
            updateStatus();
        }

        function displayError(msg) {
            const resultDiv = document.getElementById('result');
            resultDiv.className = 'result-error';
            resultDiv.style.display = 'block';
            resultDiv.innerHTML = `<strong>❌ Error:</strong> ${msg}`;
        }

        function updateStatus() {
            fetch('/status').then(r => r.json()).then(data => {
                const div = document.getElementById('status');
                div.innerHTML = `Model Status: ${data.model_loaded ? '✅ Ready' : '❌ Not Loaded'} | Memory: <strong>${data.history_count}/20</strong> events`;
                div.style.background = data.model_loaded ? '#e8f5e9' : '#ffebee';
                div.style.color = data.model_loaded ? '#2e7d32' : '#c62828';
            });
        }

        function updateHistory() {
            fetch('/history').then(r => r.json()).then(data => {
                const list = document.getElementById('historyList');
                if (data.history.length === 0) list.innerHTML = '<p style="grid-column:1/-1; text-align:center; color:#999;">Empty</p>';
                else {
                    list.innerHTML = data.history.map((item, i) => `
                        <div class="history-item">
                            <strong>Event ${data.history.length - i}</strong><br>
                            Pk: ${item.peak} | Dur: ${item.duration}s
                        </div>
                    `).join('');
                }
            });
        }

        function clearHistory() {
            if(confirm("Clear all data?")) fetch('/clear', {method:'POST'}).then(() => { updateHistory(); updateStatus(); document.getElementById('result').style.display='none'; });
        }
        
        function fillExample() {
             const exampleData = {'duration.s': 712, 'peak.c/s': 136, 'total.counts': 167304, 'x.pos.asec': 592, 'y.pos.asec': -358, 'radial': 692, 'active.region.ar': 0, 'energy.kev.i': 12, 'energy.kev.f': 25, 'energy.kev': '12-25', 'flag.1': 'A1', 'flag.2': 'P1', 'flag.3': '', 'flag.4': '', 'flag.5': ''};
             const form = document.getElementById('predictionForm');
             for (const [k, v] of Object.entries(exampleData)) if(form.elements[k]) form.elements[k].value = v;
        }

        updateStatus();
        updateHistory();
    </script>
</body>
</html>
'''

def load_model_and_preprocessor():
    """Load the trained PyTorch model and preprocessing pipeline"""
    global model, preprocessor, y_scaler, model_config
    
    try:
        print("Loading model configuration...")
        with open('model_config.json', 'r') as f:
            model_config = json.load(f)
        
        print("Loading preprocessor...")
        preprocessor = joblib.load('flare_preprocessor.joblib')
        
        print("Loading y_scaler...")
        y_scaler = joblib.load('flare_y_scaler.joblib')
        
        print("Loading PyTorch model...")
        device = torch.device('cpu')
        
        model = LSTMRegressor(
            input_size=model_config['input_size'],
            hidden_size=model_config['hidden_size'],
            num_layers=model_config['num_layers'],
            output_size=model_config['output_size']
        ).to(device)
        
        model.load_state_dict(torch.load('best_flare_model.pth', map_location=device))
        model.eval()
        return True
        
    except Exception as e:
        print(f"Error loading components: {e}")
        return False

# --- PREDICTION HELPER ---
def run_prediction_logic():
    """Uses global input_history to make a prediction."""
    if len(input_history) == 0:
        return {'error': 'No data available to predict'}

    # Prepare sequence for LSTM (needs 20 timesteps)
    # Extract just the processed data array from history
    stored_data = [item['data'] for item in input_history]
    
    if len(stored_data) < 20:
        # Pad with zeros if < 20
        padded = np.zeros((20, len(stored_data[0])))
        padded[-len(stored_data):] = stored_data
        sequence = padded
    else:
        # Take the LAST 20 items
        sequence = np.array(stored_data[-20:])
    
    sequence_tensor = torch.FloatTensor(sequence).unsqueeze(0)  # Shape: (1, 20, features)
    
    device = torch.device('cpu')
    model.eval()
    with torch.no_grad():
        prediction_scaled = model(sequence_tensor.to(device))
        prediction_scaled = prediction_scaled.cpu().numpy()
    
    prediction_seconds = y_scaler.inverse_transform(prediction_scaled)[0][0]
    prediction_hours = prediction_seconds / 3600.0
    
    return {
        'prediction_seconds': float(prediction_seconds),
        'prediction_hours': float(prediction_hours),
        'history_count': len(input_history),
        'timestamp': datetime.now().isoformat()
    }

# --- ROUTES ---

@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE)

@app.route('/upload_predict', methods=['POST'])
def upload_predict():
    """Handles Excel/CSV upload, populates history, and predicts."""
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file part'}), 400
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No selected file'}), 400

        # Read file
        if file.filename.endswith('.csv'):
            df = pd.read_csv(file)
        else:
            df = pd.read_excel(file)

        # Ensure columns exist (fill missing with sensible defaults)
        for col in ALL_FEATURES:
            if col not in df.columns:
                df[col] = '' # Fill missing strings with empty
                if col in NUMERICAL_FEATURES:
                    df[col] = 0 # Fill missing numbers with 0

        # Select only relevant columns in correct order
        df = df[ALL_FEATURES]

        # Process rows
        # We process ALL rows in the file, but input_history acts as a FIFO queue (size 20).
        # So effectively, this loads the end of the file into memory.
        
        new_items_count = 0
        
        # Transform the whole dataframe at once for speed
        processed_array = preprocessor.transform(df).toarray()
        
        # Add to history
        for i in range(len(df)):
            raw_data = df.iloc[i].to_dict()
            processed_row = processed_array[i]
            
            input_history.append({
                'data': processed_row,
                'raw': raw_data
            })
            new_items_count += 1

        # Run prediction on the newly updated state
        result = run_prediction_logic()
        return jsonify(result)

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

@app.route('/predict', methods=['POST'])
def predict():
    """Manual single entry prediction"""
    try:
        data = request.json
        if model is None: return jsonify({'error': 'Model not loaded'}), 500
        
        # Preprocess single input
        input_df = pd.DataFrame([data])
        for col in ALL_FEATURES:
            if col not in input_df.columns: input_df[col] = ''
        input_df = input_df[ALL_FEATURES]
        
        processed_input = preprocessor.transform(input_df).toarray()[0]
        
        # Add to history
        input_history.append({
            'data': processed_input,
            'raw': data
        })
        
        return jsonify(run_prediction_logic())
        
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/history', methods=['GET'])
def get_history():
    history_display = []
    # Convert deque to list for iteration
    for item in list(input_history):
        raw = item.get('raw', {})
        history_display.append({
            'duration': raw.get('duration.s', 'N/A'),
            'peak': raw.get('peak.c/s', 'N/A')
        })
    return jsonify({'history': history_display, 'count': len(input_history)})

@app.route('/clear', methods=['POST'])
def clear_history():
    input_history.clear()
    return jsonify({'message': 'History cleared'})

@app.route('/status', methods=['GET'])
def status():
    return jsonify({
        'model_loaded': model is not None,
        'history_count': len(input_history)
    })

if __name__ == '__main__':
    print("Starting Flask App...")
    if load_model_and_preprocessor():
        print("✅ Model loaded!")
        app.run(debug=True, host='0.0.0.0', port=5000)
    else:
        print("❌ Failed to load model files.")