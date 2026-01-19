import numpy as np
import itertools
import os

# 데이터 파일 경로
real_PATH = '../data/1_preM_real/M_real_1.csv'
aug_dir = '../data/1_preM_augmented/'  # 증강 데이터가 저장된 디렉토리

TICKERS = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "TSLA", "META", "BRK-B", "UNH", "JNJ", "XOM", "V", "JPM", "PG", "MA", "HD", "CVX", "MRK", "ABBV", "PEP"] 

START_DATE = '2020-01-01'
END_DATE = '2024-12-31'

S_COUNT = 16

# 실제 데이터 반영 비율 (0.0 ~ 1.0)
REAL_DATA_WEIGHT = 0.5

# ==========================================
# 전략 파라미터 생성 로직
# ==========================================
def get_strategy_params():
    """
    전략 파라미터 조합(8,800개)을 생성하여 반환합니다.
    Returns:
        numpy.ndarray: (8800, 4) -> [Entry, Hold, SL, Side]
    """
    entry_days = range(1, 23)      # 1 ~ 22
    holding_periods = range(1, 21) # 1 ~ 20
    stop_losses = range(1, 11)     # 1 ~ 10
    sides = [1, -1]                # 1, -1

    combinations = list(itertools.product(entry_days, holding_periods, stop_losses, sides))
    return np.array(combinations, dtype=int)