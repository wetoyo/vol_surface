import pandas as pd
import numpy as np
import scipy.interpolate as interpolate
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import glob
import os
import argparse
from datetime import datetime

def load_and_process_data(ticker, fetch_date):
    """
    Loads options data for a specific ticker and fetch date.
    Calculates TTM and Log-Moneyness.
    Filters for OTM options.
    """
    data_dir = os.path.join("data", ticker, fetch_date)
    
    if not os.path.exists(data_dir):
        print(f"Data directory does not exist: {data_dir}")
        return None
        
    all_files = glob.glob(os.path.join(data_dir, "*.csv"))
    
    if not all_files:
        print(f"No CSV files found in {data_dir}")
        return None

    df_list = []
    print(f"Found {len(all_files)} files.")
    for file in all_files:
        try:
            df = pd.read_csv(file)
            if not df.empty:
                df_list.append(df)
        except Exception as e:
            print(f"Error reading {file}: {e}")

    if not df_list:
        print("No valid dataframes loaded.")
        return None

    options_df = pd.concat(df_list, ignore_index=True)
    
    print(f"Total rows loaded: {len(options_df)}")

    # Ensure necessary columns exist - check spotPrice
    required_cols = ['strike', 'expirationDate', 'impliedVolatility', 'type', 'spotPrice', 'fetchDate']
    missing_cols = [col for col in required_cols if col not in options_df.columns]
    
    if missing_cols:
        print(f"Missing columns in data: {missing_cols}")
        # If spotPrice is missing, try to infer or ask user (for now just return None)
        return None

    # Filter invalid data
    original_len = len(options_df)
    options_df = options_df.dropna(subset=['impliedVolatility', 'spotPrice', 'strike'])
    options_df = options_df[(options_df['impliedVolatility'] > 0.01) & (options_df['impliedVolatility'] < 2.0)] # Filter extreme IVs
    print(f"Filtered {original_len - len(options_df)} invalid/extreme rows.")

    # Calculate TTM (Time to Maturity)
    # fetchDate and expirationDate to datetime
    options_df['fetchDate'] = pd.to_datetime(options_df['fetchDate'])
    options_df['expirationDate'] = pd.to_datetime(options_df['expirationDate'])
    
    options_df['ttm'] = (options_df['expirationDate'] - options_df['fetchDate']).dt.days / 365.0
    options_df = options_df[options_df['ttm'] > 0.002] # Remove expired or nearly zero TTM (approx < 1 day)

    # Filter OTM Options
    # Call is OTM if Strike > Spot
    # Put is OTM if Strike < Spot
    otm_calls = options_df[(options_df['type'] == 'call') & (options_df['strike'] >= options_df['spotPrice'])]
    otm_puts = options_df[(options_df['type'] == 'put') & (options_df['strike'] <= options_df['spotPrice'])]
    
    final_df = pd.concat([otm_calls, otm_puts])
    print(f"Filtered for OTM options. Remaining rows: {len(final_df)}")

    if final_df.empty:
        print("No OTM options data remaining.")
        return None

    # Calculate Log-Moneyness: ln(K/S)
    final_df['log_moneyness'] = np.log(final_df['strike'] / final_df['spotPrice'])
    
    return final_df

def plot_vol_surface(df, ticker):
    """
    Interpolates and plots the volatility surface.
    """
    if df is None or df.empty:
        print("No data available for plotting.")
        return

    # Data for interpolation
    # Use only necessary columns to avoid confusion
    points = df[['log_moneyness', 'ttm']].values
    values = df['impliedVolatility'].values

    # Check for duplicates in points (Log-Moneyness, TTM) and average them if necessary
    # Griddata can handle duplicates but averaging is cleaner
    # For simplicity, let's just use unique points or let griddata handle it (it might fail with exact duplicates)
    # Group by TTM and Moneyness and take mean IV
    grouped = df.groupby(['log_moneyness', 'ttm'])['impliedVolatility'].mean().reset_index()
    x = grouped['log_moneyness'].values
    y = grouped['ttm'].values
    z = grouped['impliedVolatility'].values

    print(f"Points for interpolation: {len(x)}")

    # Create grid
    # Determine bounds
    min_x, max_x = min(x), max(x)
    min_y, max_y = min(y), max(y)
    
    grid_x, grid_y = np.mgrid[min_x:max_x:100j, min_y:max_y:100j]

    # Cubic Interpolation
    try:
        from scipy.interpolate import griddata
        grid_z = griddata((x, y), z, (grid_x, grid_y), method='cubic')
    except Exception as e:
        print(f"Interpolation failed: {e}")
        return

    # Plotting
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')

    surf = ax.plot_surface(grid_x, grid_y, grid_z, cmap='viridis', edgecolor='none', alpha=0.8)
    
    # Blender-style Keybinds
    def on_key_press(event):
        if event.key == '1': # Front View
            ax.view_init(elev=0, azim=-90)
            print("Front View (1)")
        elif event.key == '3': # Side View
            ax.view_init(elev=0, azim=0)
            print("Side View (3)")
        elif event.key == '7': # Top View
            ax.view_init(elev=90, azim=-90)
            print("Top View (7)")
        elif event.key == '4': # Rotate Left
             ax.view_init(elev=ax.elev, azim=ax.azim - 15)
        elif event.key == '6': # Rotate Right
             ax.view_init(elev=ax.elev, azim=ax.azim + 15)
        elif event.key == '8': # Rotate Up
             ax.view_init(elev=ax.elev + 15, azim=ax.azim)
        elif event.key == '2': # Rotate Down
             ax.view_init(elev=ax.elev - 15, azim=ax.azim)
        
        fig.canvas.draw_idle()

    fig.canvas.mpl_connect('key_press_event', on_key_press)

    # Scatter plot of original points
    # Downsample for scatter if too many points
    if len(x) > 1000:
        idx = np.random.choice(len(x), 1000, replace=False)
        ax.scatter(x[idx], y[idx], z[idx], c='r', marker='o', s=2, alpha=0.3, label='Sampled Data')
    else:
        ax.scatter(x, y, z, c='r', marker='o', s=5, alpha=0.5, label='Original Data')

    ax.set_xlabel('Log-Moneyness ln(K/S)')
    ax.set_ylabel('Time to Maturity (Years)')
    ax.set_zlabel('Implied Volatility')
    ax.set_title(f'Volatility Surface for {ticker} (Cubic Interpolation)')
    
    print("Controls: Numpad 1 (Front), 3 (Side), 7 (Top), 4/6 (Rotate Azim), 2/8 (Rotate Elev)")
    
    fig.colorbar(surf, shrink=0.5, aspect=5)
    plt.legend()
    plt.show()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot volatility surface.")
    parser.add_argument("ticker", type=str, help="Ticker symbol")
    # Date default to today's date if not provided
    today_str = datetime.now().strftime('%Y-%m-%d')
    parser.add_argument("--date", type=str, default=today_str, help="Fetch date (YYYY-MM-DD)")
    
    args = parser.parse_args()
    
    print(f"Processing data for {args.ticker} from {args.date}...")
    df = load_and_process_data(args.ticker, args.date)
    
    plot_vol_surface(df, args.ticker)
