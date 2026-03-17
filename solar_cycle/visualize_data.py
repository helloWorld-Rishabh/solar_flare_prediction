import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def visualize_solar_data(file_path):
    print("--- Loading Data ---")
    try:
        df = pd.read_csv(file_path)
    except FileNotFoundError:
        print(f"Error: File '{file_path}' not found.")
        return

    # 1. Preprocessing
    # Convert string dates to datetime objects
    df['dt.start'] = pd.to_datetime(df['dt.start'], errors='coerce')
    
    # Drop invalid rows
    df = df.dropna(subset=['dt.start'])
    
    # Set index for time series manipulation
    df.set_index('dt.start', inplace=True)
    df.sort_index(inplace=True)

    print(f"Visualizing {len(df)} solar flare events from {df.index.min().year} to {df.index.max().year}")

    # 2. Setup the Dashboard
    # We will create a figure with 3 subplots (rows)
    fig, axes = plt.subplots(3, 1, figsize=(15, 12), sharex=True)
    plt.subplots_adjust(hspace=0.2) # Add space between plots

    # --- Plot 1: The Solar Cycle (Aggregated Monthly Counts) ---
    # Resample to monthly frequency to count flares per month
    monthly_counts = df.resample('M').size()
    
    # Calculate a rolling average for the smooth line
    rolling_counts = monthly_counts.rolling(window=13, center=True).mean()

    axes[0].bar(monthly_counts.index, monthly_counts, color='gray', alpha=0.3, label='Monthly Count', width=20)
    axes[0].plot(rolling_counts.index, rolling_counts, color='orange', linewidth=2, label='13-Month Smooth Trend')
    axes[0].set_title('The Solar Cycle: Frequency of Flares over Time', fontsize=14, fontweight='bold')
    axes[0].set_ylabel('Flares per Month')
    axes[0].legend(loc='upper right')
    axes[0].grid(True, alpha=0.3)

    # --- Plot 2: Intensity Over Time (Scatter Plot) ---
    # We use 'peak.c/s' (Peak Counts per Second) as a proxy for intensity
    # Using a scatter plot helps identify when the most violent flares occurred
    
    # Filter out extreme outliers for better visualization scale (optional, adjusting based on typical data)
    # We'll plot raw data but use log scale if range is huge. Let's stick to linear first but low alpha.
    axes[1].scatter(df.index, df['peak.c/s'], alpha=0.5, s=10, color='crimson')
    
    axes[1].set_title('Flare Intensity: Peak Counts per Second (Individual Events)', fontsize=14, fontweight='bold')
    axes[1].set_ylabel('Peak Counts (c/s)')
    axes[1].grid(True, alpha=0.3)
    
    # Optional: Highlight top 1% of flares
    top_flares = df[df['peak.c/s'] > df['peak.c/s'].quantile(0.99)]
    axes[1].scatter(top_flares.index, top_flares['peak.c/s'], color='black', s=20, label='Top 1% Intensity')
    axes[1].legend(loc='upper right')

    # --- Plot 3: Flare Duration ---
    # Plotting 'duration.s' to see if solar max produces longer lasting flares
    axes[2].plot(df.index, df['duration.s'], color='teal', linewidth=0.5, alpha=0.7)
    
    # Add a rolling mean for duration to see the trend
    monthly_duration = df['duration.s'].resample('M').mean()
    axes[2].plot(monthly_duration.index, monthly_duration, color='navy', linewidth=2, label='Avg Monthly Duration')
    
    axes[2].set_title('Flare Duration over Time', fontsize=14, fontweight='bold')
    axes[2].set_ylabel('Duration (Seconds)')
    axes[2].set_xlabel('Year')
    axes[2].legend(loc='upper right')
    axes[2].grid(True, alpha=0.3)

    # Final Layout adjustments
    plt.suptitle('Solar Flare Time Series Analysis', fontsize=20, y=0.95)
    
    print("Generating plot...")
    plt.show()

if __name__ == "__main__":
    filename = 'Timeseriesdatafull.csv'
    visualize_solar_data(filename)