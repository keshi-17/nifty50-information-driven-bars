import pandas as pd
import numpy as np

def _compute_bars(df, col_name, threshold):
    bars = []
    cum_val = 0
    
    if len(df) == 0:
        return pd.DataFrame()
        
    timestamps = df.index.values
    opens = df['Open'].values
    highs = df['High'].values
    lows = df['Low'].values
    closes = df['Close'].values
    vols = df['Volume'].values
    vals = df[col_name].values
    
    curr_o = opens[0]
    curr_h = highs[0]
    curr_l = lows[0]
    curr_c = closes[0]
    curr_v = 0
    
    for i in range(len(df)):
        val = vals[i]
        if pd.isna(val):
            continue
            
        cum_val += val
        
        if highs[i] > curr_h: curr_h = highs[i]
        if lows[i] < curr_l: curr_l = lows[i]
        curr_c = closes[i]
        
        if not pd.isna(vols[i]):
            curr_v += vols[i]
        
        if cum_val >= threshold:
            bars.append({
                'Date': timestamps[i],
                'Open': curr_o,
                'High': curr_h,
                'Low': curr_l,
                'Close': curr_c,
                'Volume': curr_v
            })
            
            cum_val = 0
            if i + 1 < len(df):
                curr_o = opens[i+1]
                curr_h = highs[i+1]
                curr_l = lows[i+1]
                curr_v = 0
                
    bar_df = pd.DataFrame(bars)
    if not bar_df.empty:
        bar_df.set_index('Date', inplace=True)
    return bar_df

def build_time_bars(df_1min):
    bars = df_1min.resample('1D').agg({
        'Open': 'first',
        'High': 'max',
        'Low': 'min',
        'Close': 'last',
        'Volume': 'sum'
    }).dropna()
    return bars

def build_volume_bars(df_1min, threshold=None):
    if threshold is None:
        if len(df_1min) > 0:
            daily_avg_vol = df_1min['Volume'].sum() / max(1, len(df_1min) / 375.0)
            threshold = max(1, daily_avg_vol / 100.0) # smaller threshold to get enough bars, original said 400
        else:
            raise ValueError("Threshold required for volume bars")
    return _compute_bars(df_1min, 'Volume', threshold)

def build_dollar_bars(df_1min, threshold=None):
    df_1min = df_1min.copy()
    df_1min['Dollar_Volume'] = df_1min['Close'] * df_1min['Volume']
    if threshold is None:
        if len(df_1min) > 0:
            daily_avg_dol = df_1min['Dollar_Volume'].sum() / max(1, len(df_1min) / 375.0)
            threshold = max(1, daily_avg_dol / 100.0) 
        else:
            raise ValueError("Threshold required for dollar bars")
    return _compute_bars(df_1min, 'Dollar_Volume', threshold)

def build_tick_bars(df_1min, threshold=100):
    df_1min = df_1min.copy()
    df_1min['Ticks'] = 1
    return _compute_bars(df_1min, 'Ticks', threshold)
