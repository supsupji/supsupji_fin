import yfinance as yf
import pandas as pd
import os
from tqdm import tqdm
import config

# ==========================================
# 1. 설정 (Configuration)
# ==========================================

TICKERS = config.TICKERS
START_DATE = config.START_DATE
END_DATE = config.END_DATE
path = config.close_price_dir

# ==========================================
# 2. 실행 로직
# ==========================================

# 1. 저장할 디렉토리가 없으면 생성
if not os.path.exists(path):
    os.makedirs(path)
    print(f"[Info] '{path}' 폴더를 생성했습니다.")

print(f"[Info] 총 {len(TICKERS)}개 종목의 데이터 수집을 시작합니다.")
print(f"       기간: {START_DATE} ~ {END_DATE}\n")

# 2. 티커 순회하며 다운로드
for ticker in tqdm(TICKERS, desc="Downloading"):
    try:
        df = yf.download(ticker, start=START_DATE, end=END_DATE, progress=False)
        
        if df.empty:
            print(f"\n[Warning] {ticker} 데이터가 비어있습니다. 건너뜁니다.")
            continue

        df.columns = df.columns.get_level_values(0)
        target_cols = ["Close","Open", "High", "Low", "Volume"]
        df = df[target_cols]
        
        
        df.columns.name = None

        print(df.head())
        file_name = f"stock_raw_{ticker}.csv"
        save_path = os.path.join(path, file_name)
        
        df.to_csv(save_path, index=False)
        
    except Exception as e:
        print(f"\n[Error] {ticker} 처리 중 오류 발생: {e}")

print("\n[Complete] 모든 데이터 저장이 완료되었습니다.")
print(f"           저장 위치: ./{path}/")

