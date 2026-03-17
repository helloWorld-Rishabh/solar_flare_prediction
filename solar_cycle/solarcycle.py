import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_squared_error
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings("ignore")

def analyze_solar_cycles(file_path):
    print("--- Loading and Preprocessing Data ---")
    
    # 1. Load Data
    try:
        df = pd.read_csv(file_path)
    except FileNotFoundError:
        print(f"Error: File '{file_path}' not found.")
        return

    # 2. Preprocessing
    # Check initial rows
    initial_rows = len(df)
    
    # Ensure dt.start is datetime
    df['dt.start'] = pd.to_datetime(df['dt.start'], errors='coerce')
    
    # Check for dropped rows due to parsing errors
    dropped_rows = df['dt.start'].isna().sum()
    if dropped_rows > 0:
        print(f"Warning: Dropped {dropped_rows} rows due to invalid date parsing out of {initial_rows} total rows.")
    
    # Drop rows where date conversion failed
    df = df.dropna(subset=['dt.start'])

    # Set the date as the index and SORT it (critical for time series)
    df.set_index('dt.start', inplace=True)
    df.sort_index(inplace=True)

    # Resample to Monthly frequency to create a "Solar Activity Index"
    monthly_activity = df.resample('M').size().to_frame(name='Flare_Count')

    # Fill missing months with 0 (no flares observed)
    monthly_activity = monthly_activity.fillna(0)

    # Apply Smoothing: 13-month centered rolling average (standard for solar cycles)
    monthly_activity['Smoothed'] = monthly_activity['Flare_Count'].rolling(window=13, center=True, min_periods=1).mean()

    print(f"Data range: {monthly_activity.index.min()} to {monthly_activity.index.max()}")
    print(f"Total months: {len(monthly_activity)}")

    # 3. Split Data into Train and Test
    # We will use the last 12 months (1 year) as our "Test" set to compare Real vs Predicted
    test_size = 12
    train_data = monthly_activity.iloc[:-test_size]
    test_data = monthly_activity.iloc[-test_size:]

    print(f"Training set: {len(train_data)} months")
    print(f"Test set: {len(test_data)} months")

    # 4. Define and Fit the Model (SARIMA)
    print("--- Training SARIMA Model (this may take a moment) ---")
    
    # We use a seasonality of 12 (Yearly pattern) as a proxy for local fluctuations
    model = SARIMAX(train_data['Flare_Count'], 
                    order=(1, 1, 1), 
                    seasonal_order=(1, 1, 1, 12),
                    enforce_stationarity=False,
                    enforce_invertibility=False)
    
    model_fit = model.fit(disp=False)

    # 5. Prediction (Test Set)
    print("--- Generating Predictions ---")
    start_index = len(train_data)
    end_index = len(train_data) + len(test_data) - 1
    
    predictions = model_fit.predict(start=start_index, end=end_index, dynamic=False)
    predictions.index = test_data.index

    # 6. Forecast Future
    # Adjusted to 6 years (72 months) to focus on the ~5-6 year half-cycle observation
    future_steps = 72
    future_forecast = model_fit.get_forecast(steps=future_steps)
    future_ci = future_forecast.conf_int()
    future_index = pd.date_range(start=test_data.index[-1] + pd.Timedelta(days=1), periods=future_steps, freq='M')
    future_vals = future_forecast.predicted_mean
    future_vals.index = future_index

    # 7. Visualization
    plt.figure(figsize=(14, 10))

    # Plot 1: Full History and Forecast
    plt.subplot(2, 1, 1)
    
    # Plot raw data faintly in the background
    plt.plot(train_data.index, train_data['Flare_Count'], color='blue', alpha=0.2, label='Raw Data')
    plt.plot(test_data.index, test_data['Flare_Count'], color='green', alpha=0.2)

    # Plot Smoothed Trend Lines
    plt.plot(train_data.index, train_data['Smoothed'], label='Smoothed History', color='blue', linewidth=2)
    plt.plot(test_data.index, test_data['Smoothed'], label='Smoothed Actual', color='green', linewidth=2)
    
    plt.plot(predictions.index, predictions, label='Predicted (Test Period)', color='orange', linestyle='--')
    plt.plot(future_vals.index, future_vals, label='Future Forecast (6 Years)', color='red', linestyle='--')
    
    # Fill confidence interval for future
    future_ci.index = future_index
    plt.fill_between(future_index, future_ci.iloc[:, 0], future_ci.iloc[:, 1], color='red', alpha=0.1)

    plt.title('Solar Cycle Prediction: Smoothed Activity')
    plt.ylabel('Number of Flares')
    plt.legend()
    plt.grid(True, alpha=0.3)

    # Plot 2: Zoomed in Comparison (Real vs Predicted)
    plt.subplot(2, 1, 2)
    
    # Plot raw vs smoothed for the test period
    plt.plot(test_data.index, test_data['Flare_Count'], color='green', alpha=0.3, label='Actual Raw')
    plt.plot(test_data.index, test_data['Smoothed'], label='Actual Smoothed', color='green', linewidth=2)
    
    plt.plot(predictions.index, predictions, label='Model Prediction', color='orange', marker='x', linestyle='--')
    
    plt.title('Performance Check: Real vs Predicted (Last 1 Year)')
    plt.ylabel('Number of Flares')
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()

    # Calculate Error Metric
    mse = mean_squared_error(test_data['Flare_Count'], predictions)
    rmse = np.sqrt(mse)
    print(f"--- Results ---")
    print(f"Root Mean Squared Error (RMSE) on Test Data: {rmse:.2f}")
    print("Done. Check the generated plot for visual comparison.")

if __name__ == "__main__":
    # Ensure this matches your uploaded filename exactly
    filename = 'Timeseriesdatafull.csv'
    analyze_solar_cycles(filename)