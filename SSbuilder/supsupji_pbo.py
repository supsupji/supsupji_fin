import numpy as np
import itertools
from numba import jit, prange
from tqdm import tqdm

@jit(nopython=True, cache=True, parallel=True)
def _check_augmented_pbo_numba(SS_matrix_4d, combinations, n_strats, S, weight_real):
    
    n_datasets = SS_matrix_4d.shape[0] # K + 1
    n_aug = n_datasets - 1             # K
    n_combs = combinations.shape[0]
    
    # Weight
    w_r = weight_real
    w_a = (1.0 - weight_real) / n_aug if n_aug > 0 else 0.0
    
    SQRT_252 = 15.874507866387544
    
    # 결과 저장용
    results_pbo = np.zeros(3, dtype=np.float64)
    results_pol = np.zeros(3, dtype=np.float64)
    
    # [Pre-calculation] Real Data의 Total 통계량 (OOS 계산용)
    real_ss_total = SS_matrix_4d[0]
    real_total_n = np.sum(real_ss_total[:, :, 0], axis=0)
    real_total_s = np.sum(real_ss_total[:, :, 1], axis=0)
    real_total_q = np.sum(real_ss_total[:, :, 2], axis=0)
    
    # Combination Loop
    for i in prange(n_combs):
        is_indices = combinations[i]
        
        # 모든 데이터셋(Real+Aug)의 IS Rank
        ranks_matrix = np.zeros((n_datasets, n_strats), dtype=np.float64)
        
        for d in range(n_datasets):
            current_ss = SS_matrix_4d[d]
            
            # IS 통계량
            is_n = np.zeros(n_strats, dtype=np.float64)
            is_s = np.zeros(n_strats, dtype=np.float64)
            is_q = np.zeros(n_strats, dtype=np.float64)
            
            for idx in is_indices:
                is_n += current_ss[idx, :, 0]
                is_s += current_ss[idx, :, 1]
                is_q += current_ss[idx, :, 2]
            
            # SR 계산
            
            # 평균, 분산 계산
            mean_vec = np.zeros(n_strats)
            var_vec = np.zeros(n_strats)
            
            valid_mask = (is_n > 0)
            mean_vec[valid_mask] = is_s[valid_mask] / is_n[valid_mask]
            var_vec[valid_mask] = (is_q[valid_mask] / is_n[valid_mask]) - (mean_vec[valid_mask] ** 2)
            
            # Std SR 계산
            # var < 0 보정
            sr_vec = np.full(n_strats, -999.0, dtype=np.float64)
            
            for k in range(n_strats):
                if is_n[k] > 0:
                    v = var_vec[k]
                    if v < 0: v = 0.0
                    std = np.sqrt(v)
                    if std > 0:
                        sr_vec[k] = ((mean_vec[k] - 1.0) / std) * SQRT_252
            
            
            
            
            # Rank 산출 (1 ~ N), 값이 클수록 높은 등수
            order = np.argsort(sr_vec)
            r_vec = np.empty(n_strats, dtype=np.float64)
            
            for rank_val in range(n_strats):
                orig_idx = order[rank_val]
                r_vec[orig_idx] = rank_val + 1.0
            
            ranks_matrix[d] = r_vec # r_Vec[궁금한 SR의 sr_vec index] = 해당 SR의 등수(가장 큰 SR이면 N등, 가장 작은 SR 1등)





        # 3가지 방법으로 Best Strategy 선정
        
        # tie-breaker: avg rank
        score_w_avg = ranks_matrix[0] * w_r
        if n_aug > 0:
            aug_sum = np.sum(ranks_matrix[1:], axis=0)
            score_w_avg += aug_sum * w_a
        
        
        
        # Method 1: 1등 횟수 
        score_m1 = (ranks_matrix[0] == n_strats).astype(np.float64) * w_r # 가장 우월한 SR의 index in sr_vec 만 1*w_r
        
        if n_aug > 0:
            aug_wins = np.sum(ranks_matrix[1:] == n_strats, axis=0) 
            score_m1 += aug_wins.astype(np.float64) * w_a # w_r: w_a 비율로 1등한 인덱스에 +1
            
        
        
        # Method 2: Median 상회 횟수
        cutoff = n_strats / 2.0
        score_m2 = (ranks_matrix[0] > cutoff).astype(np.float64) * w_r
        if n_aug > 0:
            aug_aboves = np.sum(ranks_matrix[1:] > cutoff, axis=0)
            score_m2 += aug_aboves.astype(np.float64) * w_a



        # Tie-Breaker 적용
        
        # find best idx1 with tie-breaker
        best_idx_1 = 0
        best_s1 = -1.0
        best_tb1 = -1.0
        
        for k in range(n_strats):
            s = score_m1[k]
            tb = score_w_avg[k] # 현재 1등인 놈의 tb 점수
            if s > best_s1:
                best_s1 = s
                best_tb1 = tb
                best_idx_1 = k
                
            elif s == best_s1: #현재 1등과 점수가 같은 놈 발견
                if tb > best_tb1: #이때 tb 점수도 높아져버리면
                    best_tb1 = tb #tb점수 최고점으로 갈아치우기
                    best_idx_1 = k # 1등 갈아치우기 
        
        
        
        # find best idx2 with tie-breaker
        best_idx_2 = 0
        best_s2 = -1.0
        best_tb2 = -1.0
        
        for k in range(n_strats):
            s = score_m2[k]
            tb = score_w_avg[k]
            if s > best_s2:
                best_s2 = s
                best_tb2 = tb
                best_idx_2 = k
            elif s == best_s2:
                if tb > best_tb2:
                    best_tb2 = tb; best_idx_2 = k
        
        
        
        # find best idx3 (weighted average only)
        best_idx_3 = np.argmax(score_w_avg)






        # OOS 검증
        # OOS 통계량 = Total - IS
        # IS 통계 (Real Data, Index 0)
        real_is_n = np.zeros(n_strats)
        real_is_s = np.zeros(n_strats)
        real_is_q = np.zeros(n_strats)
        
        current_ss = SS_matrix_4d[0]
        for idx in is_indices:
            real_is_n += current_ss[idx, :, 0]
            real_is_s += current_ss[idx, :, 1]
            real_is_q += current_ss[idx, :, 2]
            
        oos_n = real_total_n - real_is_n # OOS = Total - IS
        oos_s = real_total_s - real_is_s
        oos_q = real_total_q - real_is_q
        
        oos_sr = np.zeros(n_strats) # OOS SR Calculation
        
        # OOS SR Calc
        valid_o = (oos_n > 0)
        mean_o = np.zeros(n_strats)
        var_o = np.zeros(n_strats)
        
        mean_o[valid_o] = oos_s[valid_o] / oos_n[valid_o]
        var_o[valid_o] = (oos_q[valid_o] / oos_n[valid_o]) - (mean_o[valid_o] ** 2)
        
        # Calculate SR
        for k in range(n_strats):
            if valid_o[k]:
                v = var_o[k]
                if v < 0: v = 0.0
                std = np.sqrt(v)
                if std > 0:
                    oos_sr[k] = ((mean_o[k] - 1.0) / std) * SQRT_252
                else:
                    oos_sr[k] = 0.0
            else:
                oos_sr[k] = 0.0

        
        
        
        
        # PBO & PoL Check ---
        targets = np.array([best_idx_1, best_idx_2, best_idx_3])
        
        for m in range(3):
            idx = targets[m]
            my_sr = oos_sr[idx] #IS optimal strat의 oos SR
            
            # PoL
            if my_sr < 0:
                results_pol[m] += 1.0
            
            # PBO (Rank <= N/2)
            count_worse = np.sum(oos_sr <= my_sr)
             
            if count_worse <= (n_strats // 2):
                results_pbo[m] += 1.0

    return results_pbo, results_pol




# ==============================================================================
# Main Class
# ==============================================================================
class OverfitCheckAugmentedEngine:
    def run_analysis(self, real_ss_list, aug_ss_list, tickers, S, weight_real):
        """
        Args:
            real_ss_list: List of (S, N, 3) arrays
            aug_ss_list: List of (K, S, N, 3) arrays  <- [단순화됨]
        """
        results = {}
        
        indices = list(range(S))
        k = S // 2
        combinations = np.array(list(itertools.combinations(indices, k)), dtype=np.int32)
        n_combs = len(combinations)
        
        print(f"[Info] Augmented Analysis (W={weight_real}) Start.")
        
        for i, ticker in enumerate(tqdm(tickers, desc="PBO|PoL Calculation")):
            real_mat = real_ss_list[i]     # (S, N, 3)
            aug_block = aug_ss_list[i]     # aug_ss_list: (K, S, N, 3)의 행렬을 담은 리스트, len(aug_ss_list) == len(tickers)
            
            # Combine: (1, S, N, 3) + (K, S, N, 3) -> (K+1, S, N, 3)
            combined_mat = np.concatenate(
                (np.expand_dims(real_mat, axis=0), aug_block), #expand_dims: (S, N, 3) -> (1, S, N, 3)
                axis=0
            )
            
            n_strats = real_mat.shape[1]
            
            try:
                pbo_vec, pol_vec = _check_augmented_pbo_numba(
                    combined_mat, combinations, n_strats, S, weight_real
                )
                
                pbo_ratios = pbo_vec / n_combs
                pol_ratios = pol_vec / n_combs
                
                results[ticker] = {
                    'Method 1': {'PBO': pbo_ratios[0], 'PoL': pol_ratios[0]},
                    'Method 2': {'PBO': pbo_ratios[1], 'PoL': pol_ratios[1]},
                    'Method 3': {'PBO': pbo_ratios[2], 'PoL': pol_ratios[2]},
                }
            except Exception as e:
                print(f"[ERROR] {ticker}: {e}")
                raise e
        
        return results