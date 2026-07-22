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

    points = df[['log_moneyness', 'ttm']].values
    values = df['impliedVolatility'].values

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
    