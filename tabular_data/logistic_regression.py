# 1. Import necessary libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# --- 2. Load and Prepare the Data ---
df = pd.read_csv('tabular_data.csv')


print(f"Data loaded successfully with {df.shape[0]} rows.")


df['is_significant_flare'] = ((df['moderate flares'] > 0) | (df['severe flares'] > 0)).astype(int)


# --- 4. Define Features (X) and Target (y) ---
# Our target 'y' is the new column we just made
y = df['is_significant_flare']

# Our features 'X' are all columns *except* the flare columns (which are the answer!)
# and our new target column.
X = df.drop(['common flares', 'moderate flares', 'severe flares', 'is_significant_flare'], axis=1)

print("\n--- Feature and Target Definition ---")
print(f"Total samples: {len(y)}")
print(f"Number of 'No Flare' (0): {y.value_counts().get(0, 0)}")
print(f"Number of 'Significant Flare' (1): {y.value_counts().get(1, 0)}")
print(f"Flare Rate: {y.mean() * 100:.2f}%")

# --- 5. Identify Categorical and Numerical Features ---
# These columns have text data and need to be encoded
categorical_features = ['modified Zurich class', 'largest spot size', 'spot distribution']

# All other columns in X are numerical
numerical_features = X.columns.drop(categorical_features).tolist()

print(f"\nIdentified {len(numerical_features)} numerical features.")
print(f"Identified {len(categorical_features)} categorical features.")

# --- 6. Split Data into Training and Test Sets ---
# We split the data before any preprocessing
# test_size=0.3 means 30% of data is for testing
# random_state=42 ensures we get the same split every time we run
# stratify=y is CRITICAL for imbalanced data. It ensures the train and test
# sets have the same percentage of flares as the original dataset.
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.3,
    random_state=42,
    stratify=y
)

print("\nData split into training and testing sets.")
print(f"Training samples: {len(y_train)}")
print(f"Testing samples: {len(y_test)}")

# --- 7. Create a Preprocessing and Modeling Pipeline ---

# Create a transformer for numerical features
# StandardScaler scales data (e.g., mean=0, std=1), which is important for Logistic Regression
numerical_transformer = StandardScaler()

# Create a transformer for categorical features
# OneHotEncoder turns 'C', 'S', 'O' into numerical columns (e.g., [1, 0, 0])
# handle_unknown='ignore' prevents errors if a rare category is in the test set
categorical_transformer = OneHotEncoder(handle_unknown='ignore')

# Create a "ColumnTransformer" to apply the right transformer to the right columns
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numerical_transformer, numerical_features),
        ('cat', categorical_transformer, categorical_features)
    ])

# Create the Logistic Regression model
# class_weight='balanced' automatically adjusts for the imbalanced data
# by giving more weight to the rare class (flares)
# max_iter=1000 ensures the model has enough iterations to converge
model = LogisticRegression(
    class_weight='balanced',
    random_state=42,
    max_iter=1000
)

# Create the full pipeline:
# 1. Apply preprocessor (scaling and encoding)
# 2. Apply the classifier (Logistic Regression)
clf = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', model)
])

# --- 8. Train the Model ---
print("\nTraining the Logistic Regression model...")
clf.fit(X_train, y_train)
print("Model training complete.")

# --- 9. Evaluate the Model ---
print("\n--- Model Evaluation on Test Set ---")

# Get predictions on the unseen test data
y_pred = clf.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)
print(f"Overall Accuracy: {accuracy * 100:.2f}%")

# Display a Confusion Matrix
# [[True Negative,  False Positive],
#  [False Negative, True Positive]]
print("\nConfusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
print(cm)
print(f"True Negatives (Correctly predicted 'No Flare'): {cm[0][0]}")
print(f"False Positives (Incorrectly predicted 'Flare'):  {cm[0][1]}")
print(f"False Negatives (Incorrectly predicted 'No Flare'): {cm[1][0]}")
print(f"True Positives (Correctly predicted 'Flare'):    {cm[1][1]}")


# Display a detailed Classification Report
# This is the most important metric for imbalanced data
print("\nClassification Report:")
report = classification_report(
    y_test,
    y_pred,
    target_names=['No Flare (0)', 'Significant Flare (1)']
)
print(report)

# print("\n--- Explanation of Report ---")
# print(f"Precision (Flare): Out of all flares predicted, {classification_report(y_test, y_pred, output_dict=True)['Significant Flare (1)']['precision']:.2f} were correct.")
# print(f"Recall (Flare): The model correctly identified {classification_report(y_test, y_pred, output_dict=True)['Significant Flare (1)']['recall']:.2f} of all *actual* flares.")






import joblib

# We use joblib (which is part of the scikit-learn ecosystem)
# instead of standard 'pickle' because it's more efficient for
# saving scikit-learn models and their large numpy arrays.
model_filename = 'flare_model.joblib'

print(f"\nSaving the trained model to {model_filename}...")
try:
    # 'clf' is our entire pipeline object, including the
    # preprocessor (OHE, Scaler) and the logistic regression model.
    # Saving it ensures we use the *exact* same preprocessing on new data.
    joblib.dump(clf, model_filename)

    print(f"Model saved successfully as {model_filename}")
    print("\nTo load this model in another script, you would use:")
    print("----------------------------------------------------")
    print("import joblib")
    print(f"loaded_model = joblib.load('{model_filename}')")
    print("# 'loaded_model' is now ready to use .predict()")
    print("----------------------------------------------------")

except Exception as e:
    print(f"An error occurred while saving the model: {e}")