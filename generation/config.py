import os



TICKERS = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "TSLA", "META", "BRK-B", "UNH", "JNJ", "XOM", "V", "JPM", "PG", "MA", "HD", "CVX", "MRK", "ABBV", "PEP"] 

START_DATE = '2020-01-01'
END_DATE = '2024-12-31'


K=100
close_augmented_price_dir = "../data/0_closed_price_augmented"
preM_augmented_dir = "../data/1_preM_augmented"

Aug_seq_len = 252