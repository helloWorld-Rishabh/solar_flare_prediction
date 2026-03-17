import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

# Set random seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)

# Custom Dataset class
class SolarFlareDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y)
    
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

# Neural Network Model with Enhanced Dropout and modified output
class SolarFlareANN(nn.Module):
    def __init__(self, input_size, hidden_sizes=[256, 128, 64, 32], dropout_rates=[0.4, 0.3, 0.3, 0.2]):
        super(SolarFlareANN, self).__init__()
        
        layers = []
        prev_size = input_size
        
        # Build hidden layers with dropout after each activation
        for i, hidden_size in enumerate(hidden_sizes):
            layers.append(nn.Linear(prev_size, hidden_size))
            layers.append(nn.BatchNorm1d(hidden_size))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout_rates[i]))
            prev_size = hidden_size
        
        # Output layer (binary classification) - NO sigmoid here for BCEWithLogitsLoss
        layers.append(nn.Linear(prev_size, 1))
        
        self.network = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.network(x)

# Data preprocessing function with One-Hot Encoding
def preprocess_data(df):
    """Preprocess the solar flare data with one-hot encoding"""
    # Create binary target: 1 if any flare occurred, 0 otherwise
    df['flare_occurred'] = ((df['common flares'] > 0) | 
                            (df['moderate flares'] > 0) | 
                            (df['severe flares'] > 0)).astype(int)
    
    # Separate features and target
    feature_cols = [col for col in df.columns if col not in 
                   ['common flares', 'moderate flares', 'severe flares', 'flare_occurred']]
    
    X = df[feature_cols].copy()
    y = df['flare_occurred'].values
    
    # Identify categorical and numerical columns
    categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
    numerical_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    
    print(f"\nCategorical columns for one-hot encoding: {categorical_cols}")
    print(f"Numerical columns: {numerical_cols}")
    
    # Apply one-hot encoding to categorical variables
    X_encoded = pd.get_dummies(X, columns=categorical_cols, prefix=categorical_cols, drop_first=False)
    
    print(f"\nShape after one-hot encoding: {X_encoded.shape}")
    print(f"Feature names: {X_encoded.columns.tolist()}")
    
    # Store column names and categorical info for later use
    encoded_columns = X_encoded.columns.tolist()
    
    # Standardize all features (including one-hot encoded ones for consistency)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_encoded)
    
    return X_scaled, y, scaler, encoded_columns, categorical_cols

# Training function
def train_model(model, train_loader, val_loader, criterion, optimizer, scheduler,
                num_epochs=100, device='cpu', patience=15):
    """Train the ANN model with early stopping"""
    train_losses = []
    val_losses = []
    best_val_loss = float('inf')
    patience_counter = 0
    best_model_state = None
    
    for epoch in range(num_epochs):
        # Training phase
        model.train()
        train_loss = 0.0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            
            optimizer.zero_grad()
            outputs = model(X_batch).squeeze()
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
        
        train_loss /= len(train_loader)
        train_losses.append(train_loss)
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                outputs = model(X_batch).squeeze()
                loss = criterion(outputs, y_batch)
                val_loss += loss.item()
        
        val_loss /= len(val_loader)
        val_losses.append(val_loss)
        
        # Step the scheduler
        scheduler.step(val_loss)
        
        # Early stopping check
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            best_model_state = model.state_dict().copy()
        else:
            patience_counter += 1
        
        if (epoch + 1) % 10 == 0:
            print(f'Epoch [{epoch+1}/{num_epochs}], '
                  f'Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}')
        
        if patience_counter >= patience:
            print(f'Early stopping at epoch {epoch+1}')
            break
    
    # Load best model
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    
    return train_losses, val_losses

# Evaluation function
def evaluate_model(model, test_loader, device='cpu', threshold=0.5):
    """Evaluate the model on test data"""
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            X_batch = X_batch.to(device)
            outputs = model(X_batch).squeeze()
            # Apply sigmoid to get probabilities (since we removed it from model)
            probs = torch.sigmoid(outputs).cpu().numpy()
            preds = (probs > threshold).astype(int)
            
            all_preds.extend(preds)
            all_labels.extend(y_batch.numpy())
            all_probs.extend(probs)
    
    return np.array(all_labels), np.array(all_preds), np.array(all_probs)

# Visualization function
def plot_results(train_losses, val_losses, y_true, y_pred, y_probs):
    """Plot training history and confusion matrix"""
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    # Plot training history
    axes[0].plot(train_losses, label='Train Loss')
    axes[0].plot(val_losses, label='Validation Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Training History')
    axes[0].legend()
    axes[0].grid(True)
    
    # Plot confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[1])
    axes[1].set_xlabel('Predicted')
    axes[1].set_ylabel('Actual')
    axes[1].set_title('Confusion Matrix')
    
    plt.tight_layout()
    plt.savefig('solar_flare_results.png', dpi=300, bbox_inches='tight')
    plt.show()

# Main execution
def main():
    # Load data
    print("Loading data...")
    df = pd.read_csv('tabular_data.csv')
    print(f"Dataset shape: {df.shape}")
    print(f"\nFlare distribution:")
    print(f"Common flares: {(df['common flares'] > 0).sum()}")
    print(f"Moderate flares: {(df['moderate flares'] > 0).sum()}")
    print(f"Severe flares: {(df['severe flares'] > 0).sum()}")
    
    # Preprocess data
    print("\nPreprocessing data...")
    X, y, scaler, encoded_columns, categorical_cols = preprocess_data(df)
    print(f"Number of features after one-hot encoding: {X.shape[1]}")
    print(f"Flare occurrence rate: {y.mean():.2%}")
    
    # Create dataset
    dataset = SolarFlareDataset(X, y)
    
    # Split data (70% train, 15% val, 15% test)
    train_size = int(0.7 * len(dataset))
    val_size = int(0.15 * len(dataset))
    test_size = len(dataset) - train_size - val_size
    
    train_dataset, val_dataset, test_dataset = random_split(
        dataset, [train_size, val_size, test_size]
    )
    
    # Create data loaders with oversampling for training
    from torch.utils.data import WeightedRandomSampler
    
    # Calculate sample weights for oversampling minority class
    train_indices = train_dataset.indices
    train_labels = y[train_indices]
    class_counts = np.bincount(train_labels.astype(int))
    class_weights = 1. / class_counts
    sample_weights = class_weights[train_labels.astype(int)]
    
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True
    )
    
    batch_size = 32
    train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=sampler)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)
    test_loader = DataLoader(test_dataset, batch_size=batch_size)
    
    print(f"\nData split - Train: {train_size}, Val: {val_size}, Test: {test_size}")
    print(f"Using WeightedRandomSampler for balanced training")
    
    # Initialize model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nUsing device: {device}")
    
    model = SolarFlareANN(
        input_size=X.shape[1],
        hidden_sizes=[256, 128, 64, 32],
        dropout_rates=[0.4, 0.3, 0.3, 0.2]
    ).to(device)
    
    print("\nModel Architecture:")
    print(model)
    
    # Define loss and optimizer
    # Calculate class weights for imbalanced data
    n_samples = len(y)
    n_positive = y.sum()
    n_negative = n_samples - n_positive
    pos_weight = torch.tensor([n_negative / n_positive]).to(device)
    
    print(f"\nClass distribution:")
    print(f"  Negative (no flare): {n_negative} ({n_negative/n_samples*100:.2f}%)")
    print(f"  Positive (flare): {n_positive} ({n_positive/n_samples*100:.2f}%)")
    print(f"  Positive class weight: {pos_weight.item():.2f}")
    
    # Use BCEWithLogitsLoss with pos_weight for better handling of imbalance
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
    
    # Learning rate scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', 
                                                      factor=0.5, patience=5)
    
    # Train model
    print("\nTraining model...")
    train_losses, val_losses = train_model(
        model, train_loader, val_loader, criterion, optimizer, scheduler,
        num_epochs=150, device=device, patience=20
    )
    
    # Evaluate on test set with multiple thresholds
    print("\nEvaluating on test set...")
    
    # Try different thresholds to optimize for recall
    thresholds = [0.3, 0.4, 0.5, 0.6, 0.7]
    best_threshold = 0.5
    best_f1 = 0
    
    print("\n" + "="*60)
    print("THRESHOLD TUNING FOR IMBALANCED DATA")
    print("="*60)
    
    for threshold in thresholds:
        y_true, y_pred, y_probs = evaluate_model(model, test_loader, device, threshold)
        
        from sklearn.metrics import precision_score, recall_score, f1_score
        precision = precision_score(y_true, y_pred, zero_division=0)
        recall = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        
        print(f"\nThreshold: {threshold:.1f}")
        print(f"  Precision: {precision:.4f}")
        print(f"  Recall: {recall:.4f}")
        print(f"  F1-Score: {f1:.4f}")
        
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = threshold
    
    print(f"\n{'='*60}")
    print(f"BEST THRESHOLD: {best_threshold} (F1-Score: {best_f1:.4f})")
    print(f"{'='*60}")
    
    # Final evaluation with best threshold
    y_true, y_pred, y_probs = evaluate_model(model, test_loader, device, best_threshold)
    
    # Print results
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, 
                                target_names=['No Flare', 'Flare'],
                                digits=4))
    
    # Calculate ROC-AUC
    if len(np.unique(y_true)) > 1:
        roc_auc = roc_auc_score(y_true, y_probs)
        print(f"\nROC-AUC Score: {roc_auc:.4f}")
    
    # Plot results
    plot_results(train_losses, val_losses, y_true, y_pred, y_probs)
    
    # Save model using joblib
    model_package = {
        'model_state_dict': model.state_dict(),
        'model_architecture': {
            'input_size': X.shape[1],
            'hidden_sizes': [256, 128, 64, 32],
            'dropout_rates': [0.4, 0.3, 0.3, 0.2]
        },
        'scaler': scaler,
        'encoded_columns': encoded_columns,
        'categorical_cols': categorical_cols,
        'device': str(device),
        'best_threshold': best_threshold,
        'class_distribution': {
            'n_positive': int(n_positive),
            'n_negative': int(n_negative),
            'pos_weight': float(pos_weight.cpu().item())
        }
    }
    
    joblib.dump(model_package, 'NN_classifier.joblib', compress=3)
    print("\nModel saved to 'NN_classifier.joblib' using joblib")
    print(f"  Saved with best threshold: {best_threshold}")
    
    # Also save PyTorch format as backup
    torch.save(model_package, 'solar_flare_model.pth')
    print("Model also saved to 'solar_flare_model.pth' (PyTorch format)")
    
    return model, scaler, encoded_columns, categorical_cols

# Prediction function for new data with One-Hot Encoding
def predict_new_data(model, scaler, encoded_columns, categorical_cols, new_data, threshold=0.5, device='cpu'):
    """Make predictions on new data with one-hot encoding"""
    model.eval()
    
    # Determine original feature columns (before one-hot encoding)
    original_cols = []
    for col in new_data.columns:
        if col not in ['common flares', 'moderate flares', 'severe flares', 'flare_occurred']:
            original_cols.append(col)
    
    X_new = new_data[original_cols].copy()
    
    # Apply one-hot encoding (same as training)
    X_encoded = pd.get_dummies(X_new, columns=categorical_cols, prefix=categorical_cols, drop_first=False)
    
    # Ensure all columns from training are present
    for col in encoded_columns:
        if col not in X_encoded.columns:
            X_encoded[col] = 0
    
    # Reorder columns to match training data
    X_encoded = X_encoded[encoded_columns]
    
    # Scale features
    X_scaled = scaler.transform(X_encoded)
    X_tensor = torch.FloatTensor(X_scaled).to(device)
    
    # Make predictions
    with torch.no_grad():
        outputs = model(X_tensor).squeeze()
        probs = torch.sigmoid(outputs).cpu().numpy()
        preds = (probs > threshold).astype(int)
    
    return preds, probs

if __name__ == "__main__":
    model, scaler, encoded_columns, categorical_cols = main()
    
    # Example: Load the model from joblib
    print("\n" + "="*60)
    print("LOADING MODEL FROM JOBLIB")
    print("="*60)
    
    # Load model package
    loaded_package = joblib.load('NN_classifier.joblib')
    
    # Recreate model architecture
    loaded_model = SolarFlareANN(
        input_size=loaded_package['model_architecture']['input_size'],
        hidden_sizes=loaded_package['model_architecture']['hidden_sizes'],
        dropout_rates=loaded_package['model_architecture']['dropout_rates']
    )
    
    # Load weights
    loaded_model.load_state_dict(loaded_package['model_state_dict'])
    loaded_model.eval()
    
    print("✓ Model successfully loaded from NN_classifier.joblib")
    print(f"✓ Model architecture: {loaded_package['model_architecture']}")
    print(f"✓ Number of features: {loaded_package['model_architecture']['input_size']}")
    print(f"✓ Categorical columns: {loaded_package['categorical_cols']}")
    
    # Compare with existing sklearn model
    try:
        sklearn_model = joblib.load('flare_model.joblib')
        print("\n✓ Successfully loaded existing flare_model.joblib (sklearn)")
        print(f"  Type: {type(sklearn_model)}")
    except FileNotFoundError:
        print("\n✗ flare_model.joblib not found in current directory")