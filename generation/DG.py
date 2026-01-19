# Importing necessary libraries
import warnings
from ydata_synthetic.synthesizers.timeseries import TimeSeriesSynthesizer
from ydata_synthetic.preprocessing.timeseries import processed_stock
from ydata_synthetic.synthesizers import ModelParameters, TrainParameters
import pandas as pd
from os import path
import os
import config
import tensorflow as tf

warnings.filterwarnings('ignore')

TICKERS = config.TICKERS
START_DATE = config.START_DATE
END_DATE = config.END_DATE
K=config.K
close_price_dir = config.close_augmented_price_dir
preM_dir = config.preM_augmented_dir
seq_len=config.Aug_seq_len


for ticker in TICKERS:
    print(f"[Processing] {ticker}...")
    
    tf.compat.v1.reset_default_graph()
    
    file_path = os.path.join(close_price_dir, f"stock_raw_{ticker}.csv")
    
    if os.path.exists(file_path):
        raw_df = pd.read_csv(file_path)
    else:
        print(f"  [Error] File not found: {file_path}")
        continue
    
    
    
    # -----------------------------------------------------------
    # 2. DoppelGANger 생성
    
    # Read the data
    stock_data = processed_stock(path=file_path, seq_len=seq_len)
    stock_data = [pd.DataFrame(sd, columns = ["Close","Open","High","Low","Volume"]) for sd in stock_data] #"Adj_Close" 은 없네여
    stock_data = pd.concat(stock_data).reset_index(drop=True)

    # Define model parameters
    model_args = ModelParameters(batch_size=100,
                                lr=0.001,
                                betas=(0.5, 0.9),
                                latent_dim=3,
                                gp_lambda=10,
                                pac=10)

    train_args = TrainParameters(epochs=400, sequence_length=seq_len,
                                measurement_cols=["Close","Open","High","Low","Volume"])

    
    model_dop_gan = TimeSeriesSynthesizer(modelname='doppelganger', model_parameters=model_args)
    model_dop_gan.fit(stock_data, train_args, num_cols=["Close","Open","High","Low","Volume"])

    #samples
    synth_data = model_dop_gan.sample(n_samples=K)
    
    
    
    
    
    # -----------------------------------------------------------
    
    for k in range(K):
        close_values = synth_data[k]["Close"].values
        save_filename = f"M_augmented_{k+1}.csv"
        save_path = os.path.join(preM_dir, save_filename)
        
        if not os.path.exists(save_path):
            #파일이 없음 -> 첫 번째 티커 (파일 생성)
            
            real_dates = pd.date_range(start=START_DATE, periods=seq_len, freq='B') #'B'usiness
            real_dates_str = real_dates.strftime('%Y-%m-%d')
            
            new_df = pd.DataFrame({
                "Date": real_dates_str, 
                ticker: close_values
            })
            new_df.to_csv(save_path, index=False)
            
        else:
            #파일이 있음 -> 컬럼 추가 (Append)
            existing_df = pd.read_csv(save_path)
            existing_df[ticker] = close_values
            existing_df.to_csv(save_path, index=False)

    print(f"  -> {ticker} saved to {K} csv files.")

print(">>> All Finished.")
    
    
    