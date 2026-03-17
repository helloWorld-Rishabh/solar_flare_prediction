import pandas as pd
import joblib
import warnings
from flask import Flask, request, render_template_string

# --- PyTorch Imports ---
import torch
import torch.nn as nn
import numpy as np

# Suppress sklearn warnings
warnings.filterwarnings('ignore', category=UserWarning)

# --- 1. Define PyTorch Model Architecture ---
# This class MUST be defined so we can load the model package.
# This is the exact SolarFlareANN class from your script.
class SolarFlareANN(nn.Module):
    def __init__(self, input_size, hidden_sizes=[256, 128, 64, 32], dropout_rates=[0.4, 0.3, 0.3, 0.2]):
        super(SolarFlareANN, self).__init__()
        layers = []
        prev_size = input_size
        for i, hidden_size in enumerate(hidden_sizes):
            layers.append(nn.Linear(prev_size, hidden_size))
            layers.append(nn.BatchNorm1d(hidden_size))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout_rates[i]))
            prev_size = hidden_size
        layers.append(nn.Linear(prev_size, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)

# --- 2. Load All Models ---
app = Flask(__name__)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"--- Using device: {device} ---")

try:
    # --- Load scikit-learn Logistic Regression model ---
    model_lr = joblib.load('flare_model.joblib')
    print("--- 1. scikit-learn Logistic Regression model loaded successfully! ---")
    
    # --- Load your custom PyTorch model package ---
    print("--- 2. Loading custom PyTorch model package... ---")
    
    # 2a. Load the package dictionary
    pytorch_package = joblib.load('NN_classifier.joblib')
    print("     ... package loaded from NN_classifier.joblib")
    
    # 2b. Extract all components
    arch = pytorch_package['model_architecture']
    scaler_pytorch = pytorch_package['scaler']
    encoded_cols_pytorch = pytorch_package['encoded_columns']
    categorical_cols_pytorch = pytorch_package['categorical_cols']
    threshold_pytorch = pytorch_package['best_threshold']
    
    # 2c. Instantiate the model architecture
    model_pytorch = SolarFlareANN(
        input_size=arch['input_size'],
        hidden_sizes=arch['hidden_sizes'],
        dropout_rates=arch['dropout_rates']
    ).to(device)
    
    # 2d. Load the saved weights (the state_dict)
    model_pytorch.load_state_dict(pytorch_package['model_state_dict'])
    
    # 2e. Set model to evaluation mode (disables dropout, etc.)
    model_pytorch.eval()
    
    print("---    ... PyTorch model and preprocessors loaded successfully! ---")

except FileNotFoundError as e:
    print(f"--- FATAL ERROR: Model file not found ---")
    print(f"Error: {e}")
    print("Please make sure these 2 model files are in the directory:")
    print("1. flare_model.joblib (from logistic_regression_flares_with_ohe.py)")
    print("2. NN_classifier.joblib (from the script you just ran)")
    exit()
except Exception as e:
    print(f"--- FATAL ERROR during model loading ---")
    print(f"An error occurred: {e}")
    print("This might be a mismatch between your script and the app.")
    exit()

# Define numerical feature list (for processing)
numerical_features = ['activity', 'evolution', 'previous 24 hour flare activity', 
                      'historically-complex', 'became complex on this pass', 'area', 
                      'area of largest spot']

# --- 3. HTML Template (as a string) ---
# Updated with 2 radio buttons
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Solar Flare Predictor</title>
    <style>
        body {
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
            background-color: #f4f7f6;
            color: #333;
            display: flex;
            justify-content: center;
            align-items: center;
            min-height: 100vh;
            margin: 0;
            padding: 20px;
        }
        .container {
            background: #ffffff;
            border-radius: 12px;
            box-shadow: 0 8px 30px rgba(0,0,0,0.08);
            padding: 2.5rem;
            width: 100%;
            max-width: 600px;
        }
        h1 {
            color: #1a237e;
            text-align: center;
            margin-bottom: 1.5rem;
        }
        form {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 1.5rem;
        }
        .form-group {
            display: flex;
            flex-direction: column;
        }
        .full-width {
            grid-column: 1 / -1;
        }
        .model-choice {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 1rem;
            padding: 1rem;
            background: #f9f9f9;
            border-radius: 8px;
        }
        .model-choice label {
            font-weight: 600;
            font-size: 0.9rem;
            cursor: pointer;
            text-align: center;
        }
        label {
            font-weight: 600;
            margin-bottom: 0.5rem;
            font-size: 0.9rem;
            color: #555;
        }
        input[type="number"], select {
            padding: 0.75rem;
            border: 1px solid #ccc;
            border-radius: 8px;
            font-size: 1rem;
            transition: border-color 0.2s, box-shadow 0.2s;
        }
        input[type="number"]:focus, select:focus {
            outline: none;
            border-color: #3f51b5;
            box-shadow: 0 0 0 3px rgba(63,81,181,0.2);
        }
        button {
            grid-column: 1 / -1; /* Span both columns */
            background: linear-gradient(90deg, #3f51b5 0%, #1a237e 100%);
            color: white;
            border: none;
            padding: 1rem;
            border-radius: 8px;
            font-size: 1.1rem;
            font-weight: 600;
            cursor: pointer;
            transition: transform 0.2s, box-shadow 0.2s;
        }
        button:hover {
            transform: translateY(-2px);
            box-shadow: 0 10px 20px rgba(0,0,0,0.1);
        }
        .result {
            margin-top: 2rem;
            padding: 1.5rem;
            border-radius: 8px;
            text-align: center;
            font-size: 1.2rem;
            font-weight: 600;
        }
        .result.safe {
            background-color: #e8f5e9;
            color: #2e7d32;
        }
        .result.danger {
            background-color: #ffebee;
            color: #c62828;
        }
        .result.error {
            background-color: #fff3e0;
            color: #e65100;
        }
        .result-meta {
            font-size: 0.9rem;
            font-weight: 400;
            color: #444;
            margin-top: 0.5rem;
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>Solar Flare Predictor</h1>

        <!-- Prediction Result Box -->
        {% if result %}
        <div class="result {{ result_class }}">
            {{ result }}
            <div class="result-meta">
                Model Used: <strong>{{ model_name_display }}</strong>
                <br>
                Probability of Flare: <strong>{{ probability }}%</strong>
            </div>
        </div>
        {% endif %}

        <!-- Input Form -->
        <form action="{{ url_for('predict') }}" method="POST">
            
            <!-- Model Choice -->
            <div class="form-group full-width">
                <label style="text-align: center; margin-bottom: 0.75rem;">1. Choose a Model</label>
                <div class="model-choice">
                    <label>
                        <input type="radio" name="model_choice" value="lr" 
                        {{ 'checked' if (request_data and request_data.model_choice == 'lr') or not request_data }}>
                        Logistic Regression
                    </label>
                    <label>
                        <input type="radio" name="model_choice" value="ann_pytorch"
                        {{ 'checked' if request_data and request_data.model_choice == 'ann_pytorch' }}>
                        Custom PyTorch ANN
                    </label>
                </div>
            </div>

            <!-- Features -->
            <div class="form-group">
                <label for="zurich_class">Modified Zurich Class</label>
                <select id="zurich_class" name="modified Zurich class">
                    <option value="B" {{ 'selected' if request_data and request_data['modified Zurich class'] == 'B' }}>B</option>
                    <option value="C" {{ 'selected' if (request_data and request_data['modified Zurich class'] == 'C') or not request_data }}>C (Default)</option>
                    <option value="D" {{ 'selected' if request_data and request_data['modified Zurich class'] == 'D' }}>D</option>
                    <option value="E" {{ 'selected' if request_data and request_data['modified Zurich class'] == 'E' }}>E</option>
                    <option value="F" {{ 'selected' if request_data and request_data['modified Zurich class'] == 'F' }}>F</option>
                    <option value="H" {{ 'selected' if request_data and request_data['modified Zurich class'] == 'H' }}>H</option>
                </select>
            </div>

            <div class="form-group">
                <label for="spot_size">Largest Spot Size</label>
                <select id="spot_size" name="largest spot size">
                    <option value="S" {{ 'selected'if (request_data and request_data['largest spot size'] == 'S') or not request_data }}>S (Default)</option>
                    <option value="A" {{ 'selected' if request_data and request_data['largest spot size'] == 'A' }}>A</option>
                    <option value="H" {{ 'selected' if request_data and request_data['largest spot size'] == 'H' }}>H</option>
                    <option value="K" {{ 'selected' if request_data and request_data['largest spot size'] == 'K' }}>K</option>
                    <option value="R" {{ 'selected' if request_data and request_data['largest spot size'] == 'R' }}>R</option>
                    <option value="X" {{ 'selected' if request_data and request_data['largest spot size'] == 'X' }}>X</option>
                </select>
            </div>

            <div class="form-group">
                <label for="spot_dist">Spot Distribution</label>
                <select id="spot_dist" name="spot distribution">
                    <option value="O" {{ 'selected' if (request_data and request_data['spot distribution'] == 'O') or not request_data }}>O (Open)</option>
                    <option value="I" {{ 'selected' if request_data and request_data['spot distribution'] == 'I' }}>I (Intermediate)</option>
                    <option value="C" {{ 'selected' if request_data and request_data['spot distribution'] == 'C' }}>C (Compact)</option>
                    <option value="X" {{ 'selected' if request_data and request_data['spot distribution'] == 'X' }}>X (Unspecified)</option>
                </select>
            </div>

            <div class="form-group">
                <label for="activity">Activity</label>
                <input type="number" id="activity" name="activity" value="{{ request_data.activity if request_data else '1' }}" min="1" max="3" required>
            </div>

            <div class="form-group">
                <label for="evolution">Evolution</label>
                <input type="number" id="evolution" name="evolution" value="{{ request_data.evolution if request_data else '2' }}" min="1" max="3" required>
            </div>

            <div class="form-group">
                <label for="prev_activity">Prev. 24hr Activity</label>
                <input type="number" id="prev_activity" name="previous 24 hour flare activity" value="{{ request_data['previous 24 hour flare activity'] if request_data else '1' }}" min="1" max="5" required>
            </div>

            <div class="form-group">
                <label for="hist_complex">Historically Complex</label>
                <input type="number" id="hist_complex" name="historically-complex" value="{{ request_data['historically-complex'] if request_data else '1' }}" min="1" max="2" required>
            </div>

            <div class="form-group">
                <label for="became_complex">Became Complex</label>
                <input type="number" id="became_complex" name="became complex on this pass" value="{{ request_data['became complex on this pass'] if request_data else '1' }}" min="1" max="2" required>
            </div>

            <div class="form-group">
                <label for="area">Area</label>
                <input type="number" id="area" name="area" value="{{ request_data.area if request_data else '1' }}" min="1" max="2" required>
            </div>

            <div class="form-group">
                <label for="area_largest">Area of Largest Spot</label>
                <input type="number" id="area_largest" name="area of largest spot" value="{{ request_data['area of largest spot'] if request_data else '1' }}" min="1" max="2" required>
            </div>

            <button type="submit">Predict Flare Likelihood</button>
        </form>
    </div>
</body>
</html>
"""

# --- 4. Flask Routes ---

@app.route('/')
def home():
    """Renders the initial page with no data."""
    return render_template_string(HTML_TEMPLATE, request_data=None, result=None)

@app.route('/predict', methods=['POST'])
def predict():
    """Handles the form submission, makes a prediction, and renders the result."""
    
    # Get all form data as a dictionary
    form_data = request.form.to_dict()
    
    # 1. Separate the model choice from the feature data
    model_choice = form_data.pop('model_choice', 'lr')
    
    # 2. Create the raw input DataFrame
    try:
        # We need a DataFrame to feed to the scikit-learn pipeline
        # AND to the manual PyTorch preprocessors.
        input_data = {
            'modified Zurich class': [form_data['modified Zurich class']],
            'largest spot size': [form_data['largest spot size']],
            'spot distribution': [form_data['spot distribution']],
            'activity': [int(form_data['activity'])],
            'evolution': [int(form_data['evolution'])],
            'previous 24 hour flare activity': [int(form_data['previous 24 hour flare activity'])],
            'historically-complex': [int(form_data['historically-complex'])],
            'became complex on this pass': [int(form_data['became complex on this pass'])],
            'area': [int(form_data['area'])],
            'area of largest spot': [int(form_data['area of largest spot'])]
        }
        input_df = pd.DataFrame.from_dict(input_data)

    except Exception as e:
        # Handle bad input (e.g., non-numeric)
        return render_template_string(
            HTML_TEMPLATE,
            request_data=form_data, # Send back what they typed
            result=f"Error: Invalid input. Please check all fields. ({e})",
            result_class="error"
        )

    # 3. Make prediction based on model choice
    try:
        if model_choice == 'lr':
            model = model_lr
            model_name_display = "Logistic Regression"
            prediction = model.predict(input_df)[0]
            probabilities = model.predict_proba(input_df)[0]
            probability_of_flare = probabilities[1] * 100
            
        elif model_choice == 'ann_pytorch':
            model_name_display = "Custom PyTorch ANN"
            
            # --- This is the manual prediction process from your script ---
            # 1. Manually preprocess the data using pd.get_dummies
            X_encoded = pd.get_dummies(input_df, columns=categorical_cols_pytorch, prefix=categorical_cols_pytorch, drop_first=False)
            
            # 2. Reindex to ensure all columns from training are present and in order
            X_reindexed = X_encoded.reindex(columns=encoded_cols_pytorch, fill_value=0)
            
            # 3. Scale the data using the loaded scaler
            X_scaled = scaler_pytorch.transform(X_reindexed)
            
            # 4. Convert to tensor
            input_tensor = torch.tensor(X_scaled, dtype=torch.float32).to(device)
            
            # 5. Make prediction (with no gradients)
            with torch.no_grad():
                outputs = model_pytorch(input_tensor) # Raw logits
                
                # 6. Convert logits to probability
                prob_tensor = torch.sigmoid(outputs)
                probability_of_flare = prob_tensor.item() * 100
                
                # 7. Convert probability to 0/1 prediction using the best threshold
                prediction = (prob_tensor > threshold_pytorch).float().item()

        # 4. Format result text
        if prediction == 1:
            result_text = "Warning: Significant Flare Predicted!"
            result_class = "danger"
        else:
            result_text = "Status: All Clear. No Significant Flare Predicted."
            result_class = "safe"

    except Exception as e:
        return render_template_string(
            HTML_TEMPLATE,
            request_data=form_data,
            result=f"Error during prediction: {e}",
            result_class="error"
        )

    # 5. Re-render the template with the results and the user's inputs
    return render_template_string(
        HTML_TEMPLATE,
        result=result_text,
        result_class=result_class,
        probability=f"{probability_of_flare:.2f}",
        model_name_display=model_name_display,
        prediction=prediction,
        request_data=form_data  # Pass back the user's input to "stick" in the form
    )

# --- 5. Run the App ---
if __name__ == '__main__':
    print("--- Starting Flask App ---")
    print("Go to http://127.0.0.1:5000 in your browser")
    app.run(debug=True, use_reloader=False) # use_reloader=False can help stability