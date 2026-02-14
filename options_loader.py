import yfinance as yf
import pandas as pd
import os
import argparse
from datetime import datetime

def get_options_data(ticker):
    """
    Fetches options data for a given ticker and saves it to CSV files
    organized by expiration date in a folder structure data/ticker/date.csv.
    """
    print(f"Fetching options data for {ticker}...")
    
    try:
        tk = yf.Ticker(ticker)
        exps = tk.options
    except Exception as e:
        print(f"Error fetching options dates for {ticker}: {e}")
        return

    if not exps:
        print(f"No options data found for {ticker}.")
        return

    # Create directory structure: data/{ticker}/{fetch_date}/
    base_dir = "data"
    fetch_date = datetime.now().strftime('%Y-%m-%d')
    output_dir = os.path.join(base_dir, ticker, fetch_date)
    os.makedirs(output_dir, exist_ok=True)

    print(f"Found {len(exps)} expiration dates.")

    for date in exps:
        try:
            print(f"Fetching data for expiration: {date}")
            opt = tk.option_chain(date)
            
            calls = opt.calls
            calls['type'] = 'call'
            
            puts = opt.puts
            puts['type'] = 'put'
            
            # Combine calls and puts
            options_data = pd.concat([calls, puts])
            options_data['expirationDate'] = date
            options_data['fetchDate'] = fetch_date

            # specific for this fetch
            try:
                hist = tk.history(period="1d")
                if not hist.empty:
                    spot_price = hist['Close'].iloc[-1]
                else:
                    # Fallback or try info
                    spot_price = tk.info.get('currentPrice', tk.info.get('previousClose', None))
                    
                if spot_price:
                    options_data['spotPrice'] = spot_price
            except Exception as ex:
                print(f"Could not fetch spot price: {ex}")

            # Save to CSV
            filename = f"{date}.csv"
            filepath = os.path.join(output_dir, filename)
            
            options_data.to_csv(filepath, index=False)
            print(f"Saved {filepath}")
            
        except Exception as e:
            print(f"Failed to fetch/save data for {date}: {e}")

    print(f"Finished fetching options data for {ticker}.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fetch options data for a ticker.")
    parser.add_argument("ticker", type=str, help="The ticker symbol (e.g., SPY, AAPL)")
    args = parser.parse_args()

    get_options_data(args.ticker)
