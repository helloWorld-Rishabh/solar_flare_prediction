from flask import Flask, request, jsonify, render_template_string
import numpy as np
from collections import deque
import joblib
import json
import torch
import torch.nn as nn
from datetime import datetime
import pandas as pd

app = Flask(__name__)

# Global variables
input_history = deque(maxlen=20)
model = None
preprocessor = None
y_scaler = None
model_config = None

# Feature columns from your training code
NUMERICAL_FEATURES = [
    'duration.s', 'peak.c/s', 'total.counts', 'x.pos.asec', 
    'y.pos.asec', 'radial', 'active.region.ar', 'energy.kev.i', 'energy.kev.f'
]
CATEGORICAL_FEATURES = [
    'energy.kev', 'flag.1', 'flag.2', 'flag.3', 'flag.4', 'flag.5'
]
ALL_FEATURES = NUMERICAL_FEATURES + CATEGORICAL_FEATURES

# PyTorch LSTM Model (same architecture as training)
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

# HTML Template
HTML_TEMPLATE = '''
<!DOCTYPE html>
<html>
<head>
    <title>Solar Flare LSTM Predictor</title>
    <style>
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            max-width: 1400px;
            margin: 0 auto;
            padding: 20px;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
        }
        .container {
            background-color: white;
            padding: 30px;
            border-radius: 15px;
            box-shadow: 0 10px 30px rgba(0,0,0,0.3);
        }
        h1 {
            color: #333;
            text-align: center;
            margin-bottom: 10px;
        }
        .subtitle {
            text-align: center;
            color: #666;
            margin-bottom: 30px;
            font-style: italic;
        }
        .form-section {
            margin-bottom: 25px;
        }
        .form-section h3 {
            color: #667eea;
            border-bottom: 2px solid #667eea;
            padding-bottom: 10px;
            margin-bottom: 15px;
        }
        .form-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 15px;
        }
        .form-group {
            display: flex;
            flex-direction: column;
        }
        label {
            font-weight: 600;
            margin-bottom: 5px;
            color: #555;
            font-size: 13px;
        }
        input, select {
            padding: 10px;
            border: 2px solid #e0e0e0;
            border-radius: 6px;
            font-size: 14px;
            transition: border-color 0.3s;
        }
        input:focus, select:focus {
            outline: none;
            border-color: #667eea;
        }
        .button-group {
            display: flex;
            justify-content: center;
            gap: 15px;
            margin-top: 30px;
        }
        button {
            padding: 12px 30px;
            border: none;
            border-radius: 8px;
            cursor: pointer;
            font-size: 16px;
            font-weight: 600;
            transition: all 0.3s;
            box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        }
        .predict-btn {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
        }
        .predict-btn:hover {
            transform: translateY(-2px);
            box-shadow: 0 6px 12px rgba(0,0,0,0.2);
        }
        .clear-btn {
            background-color: #f44336;
            color: white;
        }
        .clear-btn:hover {
            background-color: #da190b;
            transform: translateY(-2px);
        }
        #result {
            margin-top: 25px;
            padding: 20px;
            border-radius: 10px;
            display: none;
        }
        .result-success {
            background: linear-gradient(135deg, #667eea15 0%, #764ba215 100%);
            border-left: 4px solid #667eea;
        }
        .result-error {
            background-color: #ffebee;
            border-left: 4px solid #f44336;
        }
        .result-value {
            font-size: 24px;
            font-weight: bold;
            color: #667eea;
            margin: 10px 0;
        }
        .history {
            margin-top: 40px;
        }
        .history h3 {
            color: #333;
            margin-bottom: 15px;
        }
        .history-grid {
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(250px, 1fr));
            gap: 10px;
        }
        .history-item {
            padding: 12px;
            background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
            border-radius: 8px;
            font-size: 12px;
            border-left: 3px solid #667eea;
        }
        .status {
            text-align: center;
            padding: 12px;
            margin: 15px 0;
            border-radius: 8px;
            font-weight: 600;
        }
        .status.ready {
            background-color: #e8f5e9;
            color: #2e7d32;
            border: 2px solid #4caf50;
        }
        .status.warning {
            background-color: #fff3e0;
            color: #e65100;
            border: 2px solid #ff9800;
        }
        .example-btn {
            background-color: #2196F3;
            color: white;
            padding: 8px 16px;
            font-size: 14px;
        }
        .example-btn:hover {
            background-color: #1976D2;
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>🌟 Solar Flare Time Predictor</h1>
        <p class="subtitle">LSTM-based prediction of time to next solar flare event</p>
        
        <div id="status" class="status"></div>
        
        <button class="example-btn" onclick="fillExample()">Fill Example Data</button>
        
        <form id="predictionForm">
            <div class="form-section">
                <h3>📊 Numerical Features</h3>
                <div class="form-grid">
                    <div class="form-group">
                        <label>Duration (s):</label>
                        <input type="number" name="duration.s" step="any" required>
                    </div>
                    <div class="form-group">
                        <label>Peak (c/s):</label>
                        <input type="number" name="peak.c/s" step="any" required>
                    </div>
                    <div class="form-group">
                        <label>Total Counts:</label>
                        <input type="number" name="total.counts" step="any" required>
                    </div>
                    <div class="form-group">
                        <label>X Position (asec):</label>
                        <input type="number" name="x.pos.asec" step="any" required>
                    </div>
                    <div class="form-group">
                        <label>Y Position (asec):</label>
                        <input type="number" name="y.pos.asec" step="any" required>
                    </div>
                    <div class="form-group">
                        <label>Radial:</label>
                        <input type="number" name="radial" step="any" required>
                    </div>
                    <div class="form-group">
                        <label>Active Region (AR):</label>
                        <input type="number" name="active.region.ar" step="any" required>
                    </div>
                    <div class="form-group">
                        <label>Energy (keV) Initial:</label>
                        <input type="number" name="energy.kev.i" step="any" required>
                    </div>
                    <div class="form-group">
                        <label>Energy (keV) Final:</label>
                        <input type="number" name="energy.kev.f" step="any" required>
                    </div>
                </div>
            </div>
            
            <div class="form-section">
                <h3>🏷️ Categorical Features</h3>
                <div class="form-grid">
                    <div class="form-group">
                        <label>Energy (keV):</label>
                        <input type="text" name="energy.kev" required>
                    </div>
                    <div class="form-group">
                        <label>Flag 1:</label>
                        <input type="text" name="flag.1" required>
                    </div>
                    <div class="form-group">
                        <label>Flag 2:</label>
                        <input type="text" name="flag.2" value="">
                    </div>
                    <div class="form-group">
                        <label>Flag 3:</label>
                        <input type="text" name="flag.3" value="">
                    </div>
                    <div class="form-group">
                        <label>Flag 4:</label>
                        <input type="text" name="flag.4" value="">
                    </div>
                    <div class="form-group">
                        <label>Flag 5:</label>
                        <input type="text" name="flag.5" value="">
                    </div>
                </div>
            </div>
            
            <div class="button-group">
                <button type="submit" class="predict-btn">🔮 Predict Time to Next Flare</button>
                <button type="button" class="clear-btn" onclick="clearHistory()">🗑️ Clear History</button>
            </div>
        </form>
        
        <div id="result"></div>
        
        <div class="history">
            <h3>📜 Input History (Last 20 Events)</h3>
            <div id="historyList" class="history-grid"></div>
        </div>
    </div>

    <script>
        function fillExample() {
            const form = document.getElementById('predictionForm');
            const exampleData = {
                'duration.s': 712,
                'peak.c/s': 136,
                'total.counts': 16704,
                'x.pos.asec': 592,
                'y.pos.asec': -358,
                'radial': 692,
                'active.region.ar': 0,
                'energy.kev.i': 12,
                'energy.kev.f': 25,
                'energy.kev': 'Dec-25',
                'flag.1': 'A1',
                'flag.2': 'P1',
                'flag.3': '',
                'flag.4': '',
                'flag.5': ''
            };
            
            for (const [key, value] of Object.entries(exampleData)) {
                const input = form.elements[key];
                if (input) input.value = value;
            }
        }

        function updateStatus() {
            fetch('/status')
                .then(response => response.json())
                .then(data => {
                    const statusDiv = document.getElementById('status');
                    const emoji = data.model_loaded ? '✅' : '⚠️';
                    statusDiv.textContent = `${emoji} Model: ${data.model_loaded ? 'Ready' : 'Not Loaded'} | History: ${data.history_count}/20 events`;
                    statusDiv.className = 'status ' + (data.model_loaded ? 'ready' : 'warning');
                });
        }

        function updateHistory() {
            fetch('/history')
                .then(response => response.json())
                .then(data => {
                    const historyDiv = document.getElementById('historyList');
                    if (data.history.length === 0) {
                        historyDiv.innerHTML = '<p style="grid-column: 1/-1; text-align:center; color:#999;">No events recorded yet</p>';
                    } else {
                        historyDiv.innerHTML = data.history.map((item, idx) => 
                            `<div class="history-item">
                                <strong>Event ${data.history.length - idx}</strong><br>
                                Duration: ${item.duration || 'N/A'}s<br>
                                Peak: ${item.peak || 'N/A'} c/s
                            </div>`
                        ).join('');
                    }
                });
        }

        document.getElementById('predictionForm').addEventListener('submit', async (e) => {
            e.preventDefault();
            
            const formData = new FormData(e.target);
            const data = {};
            formData.forEach((value, key) => {
                data[key] = value;
            });
            
            try {
                const response = await fetch('/predict', {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/json',
                    },
                    body: JSON.stringify(data)
                });
                
                const result = await response.json();
                const resultDiv = document.getElementById('result');
                
                if (result.error) {
                    resultDiv.className = 'result-error';
                    resultDiv.innerHTML = `<strong>❌ Error:</strong> ${result.error}`;
                } else {
                    resultDiv.className = 'result-success';
                    resultDiv.innerHTML = `
                        <h3>🎯 Prediction Results</h3>
                        <div class="result-value">⏱️ ${result.prediction_seconds.toFixed(2)} seconds</div>
                        <div class="result-value">⏰ ${result.prediction_hours.toFixed(2)} hours</div>
                        <p><strong>History:</strong> ${result.history_count}/20 events used for prediction</p>
                        <p><strong>Timestamp:</strong> ${new Date(result.timestamp).toLocaleString()}</p>
                    `;
                }
                
                resultDiv.style.display = 'block';
                updateHistory();
                updateStatus();
                
            } catch (error) {
                const resultDiv = document.getElementById('result');
                resultDiv.className = 'result-error';
                resultDiv.innerHTML = `<strong>❌ Error:</strong> ${error.message}`;
                resultDiv.style.display = 'block';
            }
        });

        function clearHistory() {
            if (confirm('Are you sure you want to clear all event history?')) {
                fetch('/clear', { method: 'POST' })
                    .then(() => {
                        updateHistory();
                        updateStatus();
                        alert('✅ History cleared successfully!');
                    });
            }
        }

        // Update status and history on load
        updateStatus();
        updateHistory();
        setInterval(updateStatus, 5000);
    </script>
</body>
</html>
'''

def load_model_and_preprocessor():
    """Load the trained PyTorch model and preprocessing pipeline"""
    global model, preprocessor, y_scaler, model_config
    
    try:
        # Load model configuration
        print("Loading model configuration...")
        with open('model_config.json', 'r') as f:
            model_config = json.load(f)
        print(f"Model config loaded: {model_config}")
        
        # Load preprocessor
        print("Loading preprocessor...")
        preprocessor = joblib.load('flare_preprocessor.joblib')
        print("Preprocessor loaded successfully!")
        
        # Load y_scaler
        print("Loading y_scaler...")
        y_scaler = joblib.load('flare_y_scaler.joblib')
        print("Y_scaler loaded successfully!")
        
        # Initialize and load the PyTorch model
        print("Loading PyTorch model...")
        device = torch.device('cpu')  # Use CPU for inference
        
        model = LSTMRegressor(
            input_size=model_config['input_size'],
            hidden_size=model_config['hidden_size'],
            num_layers=model_config['num_layers'],
            output_size=model_config['output_size']
        ).to(device)
        
        model.load_state_dict(torch.load('best_flare_model.pth', map_location=device))
        model.eval()
        print("Model loaded successfully!")
        
        return True
        
    except Exception as e:
        print(f"Error loading model/preprocessor: {e}")
        return False

@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        
        # Check if model is loaded
        if model is None or preprocessor is None or y_scaler is None:
            return jsonify({'error': 'Model or preprocessor not loaded'}), 500
        
        # Create DataFrame from input (preprocessor expects DataFrame)
        input_df = pd.DataFrame([data])
        
        # Ensure all expected columns are present
        for col in ALL_FEATURES:
            if col not in input_df.columns:
                input_df[col] = ''
        
        # Reorder columns to match training
        input_df = input_df[ALL_FEATURES]
        
        # Preprocess the input
        processed_input = preprocessor.transform(input_df).toarray()[0]
        
        # Add to history
        input_history.append({
            'data': processed_input,
            'raw': data
        })
        
        # Prepare sequence for LSTM (needs 20 timesteps)
        if len(input_history) < 20:
            # Pad with zeros if we don't have 20 inputs yet
            padded = np.zeros((20, len(processed_input)))
            padded[-len(input_history):] = [item['data'] for item in input_history]
            sequence = padded
        else:
            sequence = np.array([item['data'] for item in input_history])
        
        # Convert to PyTorch tensor and add batch dimension
        sequence_tensor = torch.FloatTensor(sequence).unsqueeze(0)  # Shape: (1, 20, features)
        
        # Make prediction
        device = torch.device('cpu')
        model.eval()
        with torch.no_grad():
            prediction_scaled = model(sequence_tensor.to(device))
            prediction_scaled = prediction_scaled.cpu().numpy()
        
        # Inverse transform to get actual time in seconds
        prediction_seconds = y_scaler.inverse_transform(prediction_scaled)[0][0]
        prediction_hours = prediction_seconds / 3600.0
        
        return jsonify({
            'prediction_seconds': float(prediction_seconds),
            'prediction_hours': float(prediction_hours),
            'history_count': len(input_history),
            'timestamp': datetime.now().isoformat()
        })
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 400

@app.route('/history', methods=['GET'])
def get_history():
    history_display = []
    for item in input_history:
        raw = item.get('raw', {})
        history_display.append({
            'duration': raw.get('duration.s', 'N/A'),
            'peak': raw.get('peak.c/s', 'N/A')
        })
    
    return jsonify({
        'history': history_display,
        'count': len(input_history)
    })

@app.route('/clear', methods=['POST'])
def clear_history():
    input_history.clear()
    return jsonify({'message': 'History cleared'})

@app.route('/status', methods=['GET'])
def status():
    return jsonify({
        'model_loaded': model is not None and preprocessor is not None and y_scaler is not None,
        'history_count': len(input_history),
        'max_history': 20
    })

if __name__ == '__main__':
    print("=" * 60)
    print("Starting Solar Flare Prediction Flask App")
    print("=" * 60)
    
    # Load the model on startup
    success = load_model_and_preprocessor()
    
    if success:
        print("\n✅ All components loaded successfully!")
        print("=" * 60)
    else:
        print("\n⚠️  Warning: Some components failed to load.")
        print("Please ensure the following files exist:")
        print("  - best_flare_model.pth")
        print("  - flare_preprocessor.joblib")
        print("  - flare_y_scaler.joblib")
        print("  - model_config.json")
        print("=" * 60)
    
    # Run the app
    app.run(debug=True, host='0.0.0.0', port=5000)