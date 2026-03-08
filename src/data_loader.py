import pandas as pd
import os
import glob

def load_nifty50_symbols(csv_path):
    symbols = set()
    with open(csv_path, 'r') as f:
        lines = f.readlines()
        for line in lines[1:]:  # skip header
            parts = line.strip().split(',')
            if len(parts) >= 2 and parts[1].strip().endswith('.NS'):
                symbol = parts[1].strip().replace('.NS', '')
                symbols.add(symbol)
    return sorted(list(symbols))

def load_1min_data(symbol, data_dir):
    pattern = os.path.join(data_dir, f"*_{symbol}.csv")
    files = glob.glob(pattern)
    if not files:
        raise FileNotFoundError(f"No 1-min data found for {symbol} in {data_dir}")
    
    dfs = []
    for f in files:
        df = pd.read_csv(f)
        dfs.append(df)
        
    df_all = pd.concat(dfs, ignore_index=True)
    df_all.columns = [col.strip().capitalize() for col in df_all.columns]
    
    if 'Datetime' in df_all.columns:
        df_all.rename(columns={'Datetime': 'Date'}, inplace=True)
        
    df_all['Date'] = pd.to_datetime(df_all['Date'], utc=True).dt.tz_convert('Asia/Kolkata').dt.tz_localize(None)
    df_all.sort_values('Date', inplace=True)
    df_all.set_index('Date', inplace=True)
    return df_all

def load_daily_data(symbol, csv_path):
    df = pd.read_csv(csv_path)
    df_sym = df[df['Ticker'] == f"{symbol}.NS"].copy()
    if df_sym.empty:
        raise ValueError(f"No daily data found for {symbol} in {csv_path}")
        
    df_sym['Date'] = pd.to_datetime(df_sym['Date']).dt.tz_localize(None)
    df_sym.sort_values('Date', inplace=True)
    df_sym.set_index('Date', inplace=True)
    return df_sym

def load_trendlyne(csv_path):
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()
    return df
