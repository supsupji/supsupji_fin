import pandas as pd
import numpy as np
import yfinance as yf

class DataLoader:
    
    def __init__(self):
        pass

    def load_price_data(self, file_path, start_date, end_date, tickers):
        
        
        # 1. 파일 읽기 (Date 컬럼을 datetime으로 파싱)
        df = pd.read_csv(file_path, parse_dates=['Date'], index_col='Date')
        
        # 2. 날짜 필터링
        mask = (df.index >= start_date) & (df.index <= end_date)
        df_filtered = df.loc[mask, tickers]
        
        # 3. 결측치 제거 (혹은 채우기, 여기선 dropna)
        df_filtered = df_filtered.dropna()
        
        return df_filtered

    def get_volatility(self, tickers, end_date):
        
        print("Fetching volatility data from yfinance...")
        
        # 여기서는 end_date까지만 받음
        data = yf.download(tickers, end=end_date, progress=False)['Close']
        
        if isinstance(data, pd.Series): # 티커가 1개일 경우 Series로 옴
            data = data.to_frame(name=tickers[0])
            
        volatilities = {}
        for ticker in tickers:
            if ticker in data.columns:
                
                # 일별 수익률 계산 (pct_change)
                daily_ret = data[ticker].pct_change().dropna()
                # 표본 표준편차 계산
                vol = daily_ret.std()
                volatilities[ticker] = vol
                
                
            else:
                volatilities[ticker] = 0.0 # 데이터 없을 시 0 처리 (주의 필요)
                print(f"Warning: No data found for {ticker} in yfinance")
                
        return volatilities