import pandas as pd
import numpy as np

class MatrixEngine:
    """
    데이터 전처리를 담당하여 Numpy Matrix로 변환합니다.
    """
    def to_numpy_with_month_index(self, price_df):
        """
        Dataframe을 Numpy로 변환하고, 0번 컬럼에 '월(Month) 인덱스'를 추가합니다.
        (첫 번째 날의 수익률은 1.0으로 설정하여 데이터 길이를 보존합니다.)
        """
        # 1. Daily Return 계산
        price_values = price_df.values
        
        # 2일차 ~ 마지막 날까지의 수익률 (Ratio) 계산
        calculated_returns = price_values[1:] / price_values[:-1]
        
        # 첫 날(Start Date)은 수익률 1.0으로 설정 (기준점)
        first_row = np.ones((1, calculated_returns.shape[1]))
        
        # 위아래로 붙이기 (Stack) -> 전체 N행 유지
        daily_return = np.vstack((first_row, calculated_returns))
        
        # 날짜 인덱스 (원본 그대로 유지)
        dates = price_df.index
        
        # Month Index 생성 -> 전략 적용 위함
        ym_series = dates.year * 100 + dates.month
        _, month_indices = np.unique(ym_series, return_inverse=True)
        
        # 행렬 병합 (0번 컬럼: Month Index, 나머지: Ticker별 Return)
        final_matrix = np.hstack((month_indices.reshape(-1, 1), daily_return))
        
        return final_matrix, dates







import numpy as np
from numba import jit

@jit(nopython=True, cache=True)
def _numba_strategy_logic(n_days, n_strats, returns, month_indices, month_starts, volatility, params):
    
    M = np.ones((n_days, n_strats), dtype=np.float64)

    # 전략별 Loop
    for s in range(n_strats):
        
        # 파라미터 추출
        entry_target = int(params[s, 0])  
        hold_period = int(params[s, 1]) 
        sl_mult = params[s, 2]          
        side = params[s, 3]             

        # 손절 기준
        sl_threshold = -volatility * sl_mult 

        # 월별 진입 Loop 
        for start_idx in month_starts:
            # 진입 예정일
            entry_idx = start_idx + entry_target - 1
            
            if entry_idx >= n_days:
                continue
            
            if month_indices[entry_idx] != month_indices[start_idx]:
                continue

            # Holding Period 만기일
            exit_idx = min(entry_idx + hold_period, n_days)

            # 일별 보유 Loop
            cum_ret = 0.0 # 누적 수익률

            for t in range(entry_idx, exit_idx):
                # Daily Return 가져오기
                r = returns[t]
                
                # 전략 수익률 계산: 1 + Side * (R - 1)
                strat_ret = 1 + side * (r - 1)
                
                # M 행렬에 기록
                M[t, s] = strat_ret

                # 손절 체크를 위한 누적 수익률 갱신 (복리 계산)
                cum_ret = (1 + cum_ret) * strat_ret - 1

                # 손절 조건
                if cum_ret < sl_threshold:
                    break # 보유 종료 (Loop 탈출)

    return M








class StrategyEngine:
    
    def calculate_M_matrix(self, ticker_return_vec, month_index_vec, volatility, params):
        """
        Args:
            ticker_return_vec (np.array): 1D array (T,)
            month_index_vec (np.array): 1D array (T,)
            volatility (float): scalar
            params (np.array): (8800, 4)
        Returns:
            np.array: (T, 8800) M Matrix
        """
        n_days = len(ticker_return_vec)
        n_strats = len(params)
        
        # 월이 바뀌는 시작 인덱스들
        _, start_indices = np.unique(month_index_vec, return_index=True)
        
        # Numba 함수 호출
        M_matrix = _numba_strategy_logic(
            n_days, 
            n_strats, 
            ticker_return_vec, 
            month_index_vec, 
            start_indices, 
            volatility, 
            params
        )
        
        return M_matrix

class StatisticsAggregator:
    
    def compute_ss(self, M_matrix, S):
        """
        M_matrix를 S개의 구간으로 나누어 통계량 산출
        
        Args:
            M_matrix (np.array): (T, 8800) 수익률 행렬
            S (int): 나눌 구간의 개수
            
        Returns:
            np.array: (S, 8800, 3) 크기의 3차원 배열
                      마지막 차원은 [count, sum, sum_sq]
        """
        T, N_strats = M_matrix.shape
        
        # M_S 만들기
        splits = np.array_split(M_matrix, S, axis=0)
        
        # 결과 저장소 (S, 8800, 3)
        SS_matrix = np.zeros((S, N_strats, 3))
        
        for i, block in enumerate(splits):
                        
            # 1. Count (행의 개수)
            count = block.shape[0]
            
            # 2. Sum (수직 합)
            sum_val = np.sum(block, axis=0)
            
            # 3. Sum Sq (제곱 합)
            sum_sq_val = np.sum(block ** 2, axis=0)
           
            SS_matrix[i, :, 0] = count
            SS_matrix[i, :, 1] = sum_val
            SS_matrix[i, :, 2] = sum_sq_val
            
        return SS_matrix