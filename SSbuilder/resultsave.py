import pandas as pd
import os

class resultsave():
    def save_pbo_results(self, results, path):
        data_list = []
        # results 순회 (Iteration)
        for ticker, methods in results.items():
            for method_name, metrics in methods.items():
                # 한 줄(Row) 만들기
                row = {
                    'Ticker': ticker,
                    'Method': method_name,
                    'PBO': metrics['PBO'],
                    'PoL': metrics['PoL']
                }
                data_list.append(row)

        df_results = pd.DataFrame(data_list)
        df_results.to_csv(path, index=False)