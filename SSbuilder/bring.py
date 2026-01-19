import yfinance as yf
import pandas as pd
import supsupji_config  # 설정 파일 import
import os


START_DATE = supsupji_config.START_DATE
END_DATE = supsupji_config.END_DATE
TICKERS = supsupji_config.TICKERS

def download_real_close_data():
    print(f">>> [{START_DATE} ~ {END_DATE}] 리얼 데이터 다운로드 시작...")
    
    df = yf.download(
        TICKERS, 
        start=START_DATE, 
        end=END_DATE, 
        progress=True,
        auto_adjust=False 
    )
    
    # 'Close' 컬럼만 추출
    if 'Close' in df.columns.levels[0] if isinstance(df.columns, pd.MultiIndex) else df.columns:
        real_close_df = df['Close']
    else:
        # 혹시 구조가 다를 경우
        real_close_df = df.xs('Close', axis=1, level=0)

    # 데이터 정제
    real_close_df.index.name = 'Date'
    real_close_df = real_close_df.sort_index(axis=1)

    # 결측치
    if real_close_df.isnull().sum().sum() > 0:
        print("\n[Warning] 결측치(NaN)가 존재합니다. (상장일 이슈 등)")
        print(real_close_df.isnull().sum()[real_close_df.isnull().sum() > 0])

    # CSV 저장
    save_name = "M_real_2.csv"
    SAVE_PATH = os.path.join("../data/1_preM_real", save_name)
    real_close_df.to_csv(SAVE_PATH)

    print(f"\n[Success] 저장 완료: {save_name}")
    print(f"Size: {real_close_df.shape} (Row: 날짜, Col: 종목)")
    print("-" * 30)
    print(real_close_df.head())

if __name__ == "__main__":
    download_real_close_data()