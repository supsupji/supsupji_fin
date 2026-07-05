import sys
from tqdm import tqdm
import supsupji_config as config
import supsupji_data as data
import supsupji_core as core
import supsupji_pbo as pbo  # [추가]
import numpy as np
import os
import resultsave as rs
def main():
    real_path = config.real_PATH
    aug_dir = config.aug_dir
    tickers = config.TICKERS
    start_date = config.START_DATE
    end_date = config.END_DATE
    s_count = config.S_COUNT
    real_weight = config.REAL_DATA_WEIGHT

    print(f"=== Analysis Start ===")
    print(f"Target: {tickers}")
    print(f"Period: {start_date} ~ {end_date}")

    # 전략 파라미터
    strategy_params = config.get_strategy_params()
    
    loader = data.DataLoader() 
    
    # Volatility (yfinance)
    vol_dict = loader.get_volatility(tickers, end_date=start_date) #ticker별 stop_loss 변동성을 말하는 것임. 
    
    
    
    
    #============================================================
    # Real_SS_list
    #============================================================
    
    # csv->df
    try:
        price_df = loader.load_price_data(real_path, start_date, end_date, tickers) #preM 가져오는 것임 
        #여기서 가져올 때, price_df의 column은 tickers 리스트(["AAPL", "MSFT", "GOOGL", ...]) 순서와 동일함
        #즉, 뒤에서 순서 꼬일 일 없다잉
    except FileNotFoundError:
        print(f"[Error] 파일을 찾을 수 없습니다: {real_path}")
        sys.exit(1)
    
    # M 구하기용 엔진 초기화
    mat_engine = core.MatrixEngine()
    strat_engine = core.StrategyEngine()
    stats_agg = core.StatisticsAggregator()
    

    # price_df -> M 행렬 -> Sufficient Statistic 
    numpy_data, dates = mat_engine.to_numpy_with_month_index(price_df) # 계산 속도를 위해 numpy array로 변환, 이때 수익률로 단위 바뀜 
    
    month_index_vec = numpy_data[:, 0] # 첫 column이 month_index -> 전략 적용하기 위해
    returns_matrix = numpy_data[:, 1:] # 나머지 column들이 수익률 데이터

    SS_list_real = [] # 원소가 길이 3 tuple(<-#, sum, sumsq)인 (S*N(=전략 수) matrix 의 리스트   == S*N*3 원소인 리스트, (len(tickers))

    print(">>> real SS calculation...")
    for i, ticker in enumerate(tqdm(tickers, desc="Simulating Strategies")): 
        if ticker not in price_df.columns:
            tqdm.write(f"[Skip] {ticker} not found.")
            continue

        r_vec = returns_matrix[:, i] #
        vol = vol_dict.get(ticker, 0.0) 
        
        # M Matrix 생성
        M_mat = strat_engine.calculate_M_matrix(
            ticker_return_vec=r_vec,
            month_index_vec=month_index_vec,
            volatility=vol,
            params=strategy_params
        ) 
        
        # Sufficient Statistic 계산
        SS_mat = stats_agg.compute_ss(M_mat, s_count) # ticker별 Sufficient Statistic 행렬 (S, N, 3)
        SS_list_real.append(SS_mat)

    print(f"length of SS_list_real: {len(SS_list_real)}")
    print(f"Shape of real SS matrix: {SS_list_real[0].shape if SS_list_real else 'N/A'}")
    
    
    
    
    
    #====================================================================
    # Augmented SS_list
    #====================================================================
    
    aug_ss_list = [] # aug_ss_list: (K, S, N, 3)의 행렬을 담은 리스트, len(aug_ss_list) == len(tickers)
    nan_files_idx = [2,5,8,11,13,14,16,18,20,26,29,31,35,37,39,43,56,60,63,65,68,72,77,78,81,87,89,92,93,95,98,100]  
    # nan이 발견된 파일의 인덱스
    
    ss_mat_temp = {}
    
    for l in range(len(os.listdir(aug_dir))):
        file_name = f"M_augmented_{l+1}.csv"
        if (l+1) in nan_files_idx:
            continue
        aug_path = os.path.join(aug_dir, file_name)
        
        
        try:
            price_df = loader.load_price_data(aug_path, start_date, end_date, tickers) #preM 가져오는 것임 
            #여기서 가져올 때, price_df의 column은 tickers 리스트(["AAPL", "MSFT", "GOOGL", ...]) 순서와 동일함
            #즉, 뒤에서 순서 꼬일 일 없다잉
            
        except FileNotFoundError:
            print(f"[Error] 파일을 찾을 수 없습니다: {aug_path}")
            sys.exit(1)
        
        # M 구하기용 엔진 초기화
        mat_engine = core.MatrixEngine()
        strat_engine = core.StrategyEngine()
        stats_agg = core.StatisticsAggregator()
        

        # price_df -> M 행렬 -> Sufficient Statistic 
        numpy_data, dates = mat_engine.to_numpy_with_month_index(price_df) # 계산 속도를 위해 numpy array로 변환, 이때 수익률로 단위 바뀜 
        
        month_index_vec = numpy_data[:, 0] # 첫 column이 month_index -> 전략 적용하기 위해
        returns_matrix = numpy_data[:, 1:] # 나머지 column들이 수익률 데이터

        
       

        print(">>> Augmented SS calculation...")
        
        
        for i, ticker in enumerate(tqdm(tickers, desc="Simulating Strategies")): 
            if ticker not in price_df.columns:
                tqdm.write(f"[Skip] {ticker} not found.")
                continue

            r_vec = returns_matrix[:, i] #
            vol = vol_dict.get(ticker, 0.0) 
            
            # M Matrix 생성
            M_mat = strat_engine.calculate_M_matrix(
                ticker_return_vec=r_vec,
                month_index_vec=month_index_vec,
                volatility=vol,
                params=strategy_params
            ) 
            
            
            
            # Sufficient Statistic 계산
            SS_mat = stats_agg.compute_ss(M_mat, s_count) # ticker별 Sufficient Statistic 행렬 (S, N, 3)
            

            if ss_mat_temp.get(ticker) is None:
                ss_mat_temp[ticker] = []
            
            ss_mat_temp[ticker].append(SS_mat)
        
    for ticker in tickers:
        aug_ss_list.append(np.stack(ss_mat_temp[ticker], axis=0))  # (K, S, N, 3) 행렬  제작

        
            
    
    


    # 이 위 과정을 모든 preM에 대해 반복해서 SS_list, aug_ss_list 준비
    # SS_list, none 넣고 run_analysis 호출-> 대조군 PBO, PoL 결과 얻기
    # SS_list, aug_ss_list 넣고 run_analysis 호출-> 실험군(증강) PBO, PoL 결과 얻기
    
    for w in [1, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1]:
        saver = rs.resultsave()
        print(f"\n>>> Checking Real Overfitting (W_real={1})...")
        
        pbo_engine = pbo.OverfitCheckAugmentedEngine()
        
        results = pbo_engine.run_analysis(
            real_ss_list=SS_list_real, # (S, N, 3)의 행렬을 담은 리스트, len(real_ss_list) == len(tickers)
            aug_ss_list=aug_ss_list, # aug_ss_list: (K, S, N, 3)의 행렬을 담은 리스트, len(aug_ss_list) == len(tickers)
            tickers=tickers,
            S=s_count,
            weight_real=w
        )
        
        print("\n=== Final Augmented Results ===")
        for ticker, methods in results.items():
            print(f"[{ticker}]")
            
            for m_name, res in methods.items():
                print(f"  - {m_name:<10}: PBO={res['PBO']:.4f}, PoL={res['PoL']:.4f}")
        
        saver.save_pbo_results(results, f"../data/2_results/results_w_{w}.csv")

    
    print("\n=== All Process Completed ===")

if __name__ == "__main__":
    main()