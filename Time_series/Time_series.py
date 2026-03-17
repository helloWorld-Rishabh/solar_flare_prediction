import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error
import os
import joblib  # <-- ADDED
import json    # <-- ADDED

# --- 1. Configuration ---
FILE_NAME = 'Timeseriesdatafull.csv'
TARGET_COLUMN = 'time_to_next_flare_s'
SEQUENCE_LENGTH = 20  # How many past events to look at
BATCH_SIZE = 64
NUM_EPOCHS = 10
LEARNING_RATE = 0.001
HIDDEN_SIZE = 128
NUM_LAYERS = 2

# --- ADDED FILE PATHS ---
BEST_MODEL_PATH = 'best_flare_model.pth'
PREPROCESSOR_PATH = 'flare_preprocessor.joblib'
Y_SCALER_PATH = 'flare_y_scaler.joblib'
MODEL_CONFIG_PATH = 'model_config.json'

# --- 2. Load and Prepare Data ---
print("Loading and preparing data...")
df = pd.read_csv(FILE_NAME)

# Convert to datetime and sort
df['dt.start'] = pd.to_datetime(df['dt.start'])
df = df.sort_values(by='dt.start').reset_index(drop=True)

# Create the target variable: time (in seconds) from the current event to the next
df[TARGET_COLUMN] = (df['dt.start'].shift(-1) - df['dt.start']).dt.total_seconds()

# Drop the last row, which has a NaN target
df = df.dropna(subset=[TARGET_COLUMN])

# Define feature columns
numerical_features = [
    'duration.s', 'peak.c/s', 'total.counts', 'x.pos.asec', 
    'y.pos.asec', 'radial', 'active.region.ar', 'energy.kev.i', 'energy.kev.f'
]
categorical_features = [
    'energy.kev', 'flag.1', 'flag.2', 'flag.3', 'flag.4', 'flag.5'
]
all_features = numerical_features + categorical_features

# --- 3. Preprocessing Pipeline ---

# Numerical features: Impute with median, then scale
numerical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

# Categorical features: Impute with 'Missing', then OneHotEncode
categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='constant', fill_value='Missing')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

# Combine pipelines
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numerical_transformer, numerical_features),
        ('cat', categorical_transformer, categorical_features)
    ])

# --- 4. Chronological Data Split (Train/Val/Test) ---
print("Splitting data chronologically...")
# 70% Train, 15% Validation, 15% Test
train_split_idx = int(len(df) * 0.70)
val_split_idx = int(len(df) * 0.85)

train_df = df.iloc[:train_split_idx]
val_df = df.iloc[train_split_idx:val_split_idx]
test_df = df.iloc[val_split_idx:]

# Separate features (X) and target (y)
X_train = train_df[all_features]
y_train = train_df[TARGET_COLUMN].values.reshape(-1, 1)

X_val = val_df[all_features]
y_val = val_df[TARGET_COLUMN].values.reshape(-1, 1)

X_test = test_df[all_features]
y_test = test_df[TARGET_COLUMN].values.reshape(-1, 1)

# --- 5. Fit Preprocessor and Scale Data ---
print("Fitting preprocessor and scaling data...")

# Fit the preprocessor ONLY on the training data
preprocessor.fit(X_train)

# --- ADDED: SAVE PREPROCESSOR ---
print(f"Saving preprocessor to {PREPROCESSOR_PATH}")
joblib.dump(preprocessor, PREPROCESSOR_PATH)

# Transform all sets
X_train_processed = preprocessor.transform(X_train).toarray()
X_val_processed = preprocessor.transform(X_val).toarray()
X_test_processed = preprocessor.transform(X_test).toarray()

# --- 6. Scale Target Variable (y) ---
# Scaling the target is crucial for stable training in regression
y_scaler = StandardScaler()
y_train_scaled = y_scaler.fit_transform(y_train)

# --- ADDED: SAVE Y_SCALER ---
print(f"Saving y_scaler to {Y_SCALER_PATH}")
joblib.dump(y_scaler, Y_SCALER_PATH)

y_val_scaled = y_scaler.transform(y_val)
y_test_scaled = y_scaler.transform(y_test)

# --- 7. Custom PyTorch Dataset for Sequences ---
class FlareSequenceDataset(Dataset):
    def __init__(self, features, targets, sequence_length):
        self.features = features
        self.targets = targets
        self.sequence_length = sequence_length

    def __len__(self):
        # We can create sequences up to the last available target
        return len(self.features) - self.sequence_length + 1

    def __getitem__(self, idx):
        # End index for the sequence
        end_idx = idx + self.sequence_length
        
        # Input sequence (X): [idx, ..., end_idx-1]
        x_seq = self.features[idx:end_idx]
        
        # Target (y): The target associated with the *last* item in the sequence
        # This predicts the time from the last event to the next one
        y_target = self.targets[end_idx - 1]
        
        return torch.FloatTensor(x_seq), torch.FloatTensor(y_target)

# Create Datasets
train_dataset = FlareSequenceDataset(X_train_processed, y_train_scaled, SEQUENCE_LENGTH)
val_dataset = FlareSequenceDataset(X_val_processed, y_val_scaled, SEQUENCE_LENGTH)
test_dataset = FlareSequenceDataset(X_test_processed, y_test_scaled, SEQUENCE_LENGTH)

# Create DataLoaders
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=False) # Shuffle=False is good practice for time series
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

print(f"Train sequences: {len(train_dataset)}, Val sequences: {len(val_dataset)}, Test sequences: {len(test_dataset)}")

# --- 8. Define the LSTM Model ---
class LSTMRegressor(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size):
        super(LSTMRegressor, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # batch_first=True makes input/output tensors shape (batch_size, seq_length, features)
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=0.2)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        # Set initial hidden and cell states
        device = x.device
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(device)
        
        # Forward propagate LSTM
        lstm_out, _ = self.lstm(x, (h0, c0))
        
        # We only want the output from the last time step
        last_time_step_out = lstm_out[:, -1, :]
        
        # Pass through the fully-connected layer
        out = self.fc(last_time_step_out)
        return out

# --- 9. Training and Validation ---
print("Starting model training...")

# Determine input size from processed features
input_size = X_train_processed.shape[1]
output_size = 1

# --- ADDED: SAVE MODEL CONFIG ---
print(f"Saving model config to {MODEL_CONFIG_PATH}")
model_config = {
    "input_size": input_size,
    "hidden_size": HIDDEN_SIZE,
    "num_layers": NUM_LAYERS,
    "output_size": output_size,
    "sequence_length": SEQUENCE_LENGTH,
    "all_features": all_features
}
with open(MODEL_CONFIG_PATH, 'w') as f:
    json.dump(model_config, f, indent=4)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

model = LSTMRegressor(input_size, HIDDEN_SIZE, NUM_LAYERS, output_size).to(device)
criterion = nn.MSELoss() # Mean Squared Error for regression
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

best_val__loss = float('inf')

for epoch in range(NUM_EPOCHS):
    # --- Training Phase ---
    model.train()
    total_train_loss = 0
    for i, (sequences, targets) in enumerate(train_loader):
        sequences, targets = sequences.to(device), targets.to(device)
        
        # Forward pass
        outputs = model(sequences)
        loss = criterion(outputs, targets)
        
        # Backward pass and optimize
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        total_train_loss += loss.item()
        
    avg_train_loss = total_train_loss / len(train_loader)

    # --- Validation Phase ---
    model.eval()
    total_val_loss = 0
    with torch.no_grad():
        for sequences, targets in val_loader:
            sequences, targets = sequences.to(device), targets.to(device)
            outputs = model(sequences)
            loss = criterion(outputs, targets)
            total_val_loss += loss.item()
            
    avg_val_loss = total_val_loss / len(val_loader)
    
    print(f'Epoch [{epoch+1}/{NUM_EPOCHS}], Train Loss: {avg_train_loss:.6f}, Val Loss: {avg_val_loss:.6f}')
    
    # Save the best model
    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        torch.save(model.state_dict(), BEST_MODEL_PATH)
        print(f'New best model saved to {BEST_MODEL_PATH} (Val Loss: {avg_val_loss:.6f})')

print("Training complete.")

# --- 10. Final Evaluation on Test Set ---
print("Evaluating model on test set...")

# Load the best model
model.load_state_dict(torch.load(BEST_MODEL_PATH))
model.eval()

all_predictions = []
all_targets = []

with torch.no_grad():
    for sequences, targets in test_loader:
        sequences, targets = sequences.to(device), targets.to(device)
        outputs = model(sequences)
        
        all_predictions.append(outputs.cpu().numpy())
        all_targets.append(targets.cpu().numpy())

# Concatenate all batches
all_predictions = np.concatenate(all_predictions, axis=0)
all_targets = np.concatenate(all_targets, axis=0)

# IMPORTANT: Inverse transform (un-scale) the predictions and targets
predictions_unscaled = y_scaler.inverse_transform(all_predictions)
targets_unscaled = y_scaler.inverse_transform(all_targets)

# Calculate final metrics
mae_seconds = mean_absolute_error(targets_unscaled, predictions_unscaled)
mae_hours = mae_seconds / 3600.0

print("\n--- Final Model Evaluation (Test Set) ---")
print(f"Mean Absolute Error (MAE): {mae_seconds:.2f} seconds")
print(f"Mean Absolute Error (MAE): {mae_hours:.2f} hours")

# Compare to a simple baseline (predicting the mean time from the test set)
baseline_pred = np.full_like(targets_unscaled, y_test.mean())
baseline_mae_seconds = mean_absolute_error(targets_unscaled, baseline_pred)
baseline_mae_hours = baseline_mae_seconds / 3600.0

print("\n--- Baseline Model (Always Guessing Average) ---")
print(f"Baseline MAE: {baseline_mae_seconds:.2f} seconds")
print(f"Baseline MAE: {baseline_mae_hours:.2f} hours")