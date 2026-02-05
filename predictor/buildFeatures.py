import numpy as np
import pandas as pd
import krakenTradeData

import FileHandler as fh


def LoadIntervalMarketStats(interval):
    intervalDirectory = fh.trainingDirectory + "/_" + str(interval)
    dataPath = intervalDirectory + "_Minute_Intervals_IntervalMarketStats.pkl"
    intervalMarketStatsDF = pd.read_pickle(dataPath)
    return intervalMarketStatsDF


def build_features(resample_interval_minutes, start_timestamp = '2021-01-01 00:00:00'):
    print('Loading trade data.', flush=True)
    trades = krakenTradeData.LoadRawTradeData()
    
    # Convert the numpy array to a pandas DataFrame
    print('Converting to DataFrame.', flush=True)
    columns = ['price', 'volume', 'timestamp', 'buy_sell']
    data = pd.DataFrame(trades, columns=columns)
    
    # Convert timestamp to datetime and set as index
    data['timestamp'] = pd.to_datetime(data['timestamp'], unit='s').dt.tz_localize('UTC')
    data.set_index('timestamp', inplace=True)
    data.sort_index(inplace=True)
    
    if not start_timestamp == None:
        start_timestamp = pd.to_datetime(start_timestamp).tz_localize('UTC')
        data = data[data.index >= start_timestamp] 
    
    # Resample the data
    resample_interval = f'{resample_interval_minutes}min'
    first_timestamp = data.index[0].ceil(resample_interval)
    last_timestamp = data.index[-1].floor(resample_interval)
    data = data[(data.index >= first_timestamp) & (data.index <= last_timestamp)]
    
    # Calculate total volume first to identify no-trade intervals
    print('Calculating total volume per interval.', flush=True)
    total_volume = data['volume'].resample(resample_interval, label='right', closed='right').sum()
    total_volume.fillna(0, inplace=True)  # Fill NaNs with zero before identifying no_trade_intervals
    
    # Identify intervals with no trading activity (total_volume == 0)
    no_trade_intervals = total_volume[total_volume == 0].index
    
    # Create OHLC features
    print('Building OHLC.', flush=True)
    resampled_data = data['price'].resample(resample_interval, label='right', closed='right').ohlc()
    
    nan_rows = resampled_data[resampled_data.isna().any(axis=1)].index
    
    # Forward-fill price data for intervals with no trading activity
    if nan_rows.isin(no_trade_intervals).all():
        resampled_data[['open', 'high', 'low', 'close']] = resampled_data[['open', 'high', 'low', 'close']].ffill()
    else:
        raise ValueError("NaN values detected in OHLC not due to no trading activity!")
        
    print('Calculating percent change in close prices.', flush=True)
    resampled_data['close_pct_change'] = resampled_data['close'].pct_change() * 100
    #resampled_data['close_pct_change'].fillna(0, inplace=True)
    
    # Add total_volume to resampled_data
    resampled_data['total_volume'] = total_volume  # total_volume already has NaNs filled with zero
    del total_volume
    
    # Build volume stats for buy and sell volumes
    print('Building volume stats.', flush=True)
    resampled_data['buy_volume'] = data[data['buy_sell'] == 98.0]['volume'].resample(resample_interval, label='right', closed='right').sum()
    resampled_data['sell_volume'] = data[data['buy_sell'] == 115.0]['volume'].resample(resample_interval, label='right', closed='right').sum()
    
    # Fill NaNs in buy_volume and sell_volume with zero
    nan_rows = resampled_data[resampled_data['buy_volume'].isna() & resampled_data['sell_volume'].isna()].index
    if nan_rows.empty or nan_rows.index.isin(no_trade_intervals).all():
        resampled_data['buy_volume'].fillna(0, inplace=True)
        resampled_data['sell_volume'].fillna(0, inplace=True)
    else:
        raise ValueError("NaN values detected in buy or sell volumes not due to no trading activity!")
    
    # Number of trades
    print('Building number of trades.', flush=True)
    resampled_data['num_trades'] = data['price'].resample(resample_interval, label='right', closed='right').count()
    if resampled_data['num_trades'].isna().any():
        raise ValueError("NaN values detected in num_trades not due to no trading activity!")
        
    print('Building ATR.', flush=True)
    resampled_data['previous_close'] = resampled_data['close'].shift(1)
    resampled_data['tr'] = resampled_data[['high', 'low', 'previous_close']].apply(
        lambda row: max(
            row['high'] - row['low'],
            abs(row['high'] - row['previous_close']),
            abs(row['low'] - row['previous_close'])
        ), axis=1
    )
    resampled_data['atr_14'] = resampled_data['tr'].rolling(window=14).mean()
    # Clean up intermediate columns
    resampled_data.drop(columns=['previous_close', 'tr'], inplace=True)
    
    print('Building Stochastic Oscillator.', flush=True)
    low_14 = resampled_data['low'].rolling(window=14).min()
    high_14 = resampled_data['high'].rolling(window=14).max()
    resampled_data['%K'] = ((resampled_data['close'] - low_14) / (high_14 - low_14 + 1e-10)) * 100
    resampled_data['%D'] = resampled_data['%K'].rolling(window=3).mean()
    
    print('Building Williams %R.', flush=True)
    resampled_data['willr'] = ((high_14 - resampled_data['close']) / (high_14 - low_14 + 1e-10)) * -100
    
    print('Building On-Balance Volume (OBV).', flush=True)
    resampled_data['obv'] = (np.sign(resampled_data['close'].diff()) * resampled_data['total_volume']).fillna(0).cumsum()
    
    print('Building Commodity Channel Index (CCI).', flush=True)
    tp = (resampled_data['high'] + resampled_data['low'] + resampled_data['close']) / 3
    tp_sma = tp.rolling(window=20).mean()
    mean_deviation = tp.rolling(window=20).apply(lambda x: np.mean(np.abs(x - x.mean())), raw=False)
    resampled_data['cci'] = (tp - tp_sma) / (0.015 * mean_deviation + 1e-10)
    
    print('Building Rolling Volatility.', flush=True)
    resampled_data['volatility_14'] = resampled_data['close_pct_change'].rolling(window=14).std()
    
    print('Building Price Rate of Change (ROC).', flush=True)
    resampled_data['roc_14'] = resampled_data['close'].pct_change(periods=14) * 100
    
    print('Building Cumulative Returns.', flush=True)
    resampled_data['cumulative_return'] = (1 + resampled_data['close_pct_change'] / 100).cumprod() - 1
    
    # Price-based differences
    print('Building OHLC ratios.', flush=True)
    resampled_data['HighOpenRatio'] = resampled_data['high'] / resampled_data['open']
    resampled_data['HighCloseRatio'] = resampled_data['high'] / resampled_data['close']
    resampled_data['HighLowRatio'] = resampled_data['high'] / resampled_data['low']
    resampled_data['LowOpenRatio'] = resampled_data['low'] / resampled_data['open']
    resampled_data['LowCloseRatio'] = resampled_data['low'] / resampled_data['close']
    resampled_data['OpenCloseRatio'] = resampled_data['open'] / resampled_data['close']
    
    # Handle NaNs in price-based differences (occurs if prices are NaN)
    any_diff_nans = resampled_data[['HighOpenRatio', 'HighCloseRatio', 'HighLowRatio', 'LowOpenRatio', 'LowCloseRatio', 'OpenCloseRatio']].isna().any().any()
    
    if any_diff_nans:
        raise ValueError("NaN values detected in price differences not due to no trading activity!")
    
    # VWAP
    print('Building VWAP.', flush=True)    
    price_x_volume = data['price'] * data['volume']
    price_x_volume = price_x_volume.resample(resample_interval, label='right', closed='right').sum()
    
    resampled_data['vwap_pct'] = (((price_x_volume / resampled_data['total_volume']) / resampled_data['close']) - 1) * 100
    # Handle divisions by zero for intervals with zero volume
    nan_rows = resampled_data[resampled_data['vwap_pct'].isna()].index
    if nan_rows.isin(no_trade_intervals).all():
        resampled_data['vwap_pct'].fillna(method='ffill', inplace=True)
    else:
        raise ValueError("NaN values detected in vwap not due to no trading activity!")
    
    # Buy/Sell Ratio
    print('Building Buy/Sell ratio.', flush=True)
    total_buy_sell_volume = resampled_data['buy_volume'] + resampled_data['sell_volume']
    resampled_data['buy_sell_ratio'] = resampled_data['buy_volume'] / (total_buy_sell_volume + 1e-10)
    # For intervals with no trading activity, set buy_sell_ratio to 0.5 (neutral)
    resampled_data.loc[no_trade_intervals, 'buy_sell_ratio'] = 0.5
    
    # Order Flow Imbalance (OFI)
    print('Building OFI.', flush=True)
    resampled_data['ofi'] = resampled_data['buy_volume'] - resampled_data['sell_volume']
    
    # Momentum and Trend Indicators
    print('Building momentum and trend indicators.', flush=True)
    resampled_data['momentum_5_pct'] = resampled_data['close_pct_change'] - resampled_data['close_pct_change'].shift(5)
    resampled_data['ema_12_pct'] = resampled_data['close_pct_change'].ewm(span=12, adjust=False).mean()
    resampled_data['ema_26_pct'] = resampled_data['close_pct_change'].ewm(span=26, adjust=False).mean()
    
    # Bollinger Bands
    print('Building Bollinger Bands.', flush=True)
    def compute_bollinger_bands(data, window=20):
        sma = data['close_pct_change'].rolling(window=window).mean()
        std = data['close_pct_change'].rolling(window=window).std()
        upper_band = sma + 2 * std
        lower_band = sma - 2 * std
        return upper_band, lower_band
    
    resampled_data['upper_band_pct'], resampled_data['lower_band_pct'] = compute_bollinger_bands(resampled_data)
    
    # RSI (Relative Strength Index)
    print('Building RSI.', flush=True)
    def compute_rsi(data, window=14):
        delta = data['close_pct_change'].diff()
        gain = delta.where(delta > 0, 0)
        loss = -delta.where(delta < 0, 0)
        avg_gain = gain.rolling(window=window).mean()
        avg_loss = loss.rolling(window=window).mean()
        rs = avg_gain / (avg_loss + 1e-10)
        rsi = 100 - (100 / (1 + rs))
        return rsi
    
    resampled_data['rsi_pct'] = compute_rsi(resampled_data)
    
    # MACD (Moving Average Convergence Divergence)
    print('Building MACD.', flush=True)
    def compute_macd(data, short_window=12, long_window=26, signal_window=9):
        short_ema = data['close_pct_change'].ewm(span=short_window, adjust=False).mean()
        long_ema = data['close_pct_change'].ewm(span=long_window, adjust=False).mean()
        macd = short_ema - long_ema
        signal = macd.ewm(span=signal_window, adjust=False).mean()
        return macd, signal
    
    resampled_data['macd_pct'], resampled_data['signal_pct'] = compute_macd(resampled_data)
    
    # Liquidity Ratio
    print('Building liquidity ratio.', flush=True)
    epsilon = 1e-10
    resampled_data['liquidity_ratio_pct'] = (resampled_data['total_volume'] / (resampled_data['high'] - resampled_data['low'] + epsilon)) / resampled_data['close_pct_change'].abs().replace(0, epsilon) * 100
    # Handle infinite values and fill NaNs
    resampled_data.loc[no_trade_intervals, 'liquidity_ratio_pct'] = 0

    resampled_data.drop(columns = ['open', 'high', 'low'], inplace = True)

    
    # Handle NaNs from rolling calculations
    print('Handling NaNs from rolling calculations.', flush=True)
    max_rolling_window = 26  # Maximum window size used in rolling calculations (e.g., EMA_26)
    resampled_data = resampled_data.iloc[max_rolling_window:]  # Drop initial rows where rolling stats are NaN
    
    resampled_data['hour'] = resampled_data.index.hour
    resampled_data['day_of_week'] = resampled_data.index.dayofweek
    resampled_data['month'] = resampled_data.index.month
    
    # Cyclical encoding for 'hour'
    resampled_data['hour_sin'] = np.sin(2 * np.pi * resampled_data['hour']/24)
    resampled_data['hour_cos'] = np.cos(2 * np.pi * resampled_data['hour']/24)
    
    # Cyclical encoding for 'day_of_week'
    resampled_data['day_of_week_sin'] = np.sin(2 * np.pi * resampled_data['day_of_week']/7)
    resampled_data['day_of_week_cos'] = np.cos(2 * np.pi * resampled_data['day_of_week']/7)
    
    # Cyclical encoding for 'month'
    resampled_data['month_sin'] = np.sin(2 * np.pi * resampled_data['month'] / 12)
    resampled_data['month_cos'] = np.cos(2 * np.pi * resampled_data['month'] / 12)
    
    # Drop original 'hour' and 'day_of_week' if not needed
    resampled_data.drop(columns=['hour', 'day_of_week', 'month'], inplace=True)
    
    # Final check for NaNs
    if resampled_data.isna().any().any():
        raise ValueError("Remaining NaN values detected.", flush=True)
    
    # Save the processed data
    intervalDirectory = fh.trainingDirectory + f"/_{resample_interval_minutes}"
    dataPath = intervalDirectory + "_Minute_Intervals_IntervalMarketStats.pkl"
    resampled_data.to_pickle(dataPath)
