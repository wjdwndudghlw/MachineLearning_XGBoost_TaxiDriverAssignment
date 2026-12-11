# MachineLearning_XGBoost_TaxiDriverAssignment
## 택시 수요 예측과 인센티브 배분

- 1. 폴더 구조
    
    ```
    ├── README.md
    ├── data/ # raw/는 .gitignore 처리, demand_table.csv, allocation.csv
    ├── docs/ data_card.md, incentive_memo.md, code_artifact.md, pred_vs_actual.png
    ├── module1_preprocessing/preprocess.py
    ├── module2_prediction/predict.py
    └── module3_incentive/incentive.py
    └── README.md
    ```
    
- 2. 환경 설정
    
    ```bash
    python -m venv .venv && source .venv/bin/activate
    pip install pandas numpy xgboost matplotlib scikit-learn pyarrow
    ```
    
- 3. 데이터 내려받기
    1. cmd 명령어
    
    ```sql
    curl -L -o data\raw\fhvhv_tripdata_2024-01.parquet https://d37ci6vzurychx.cloudfront.net/trip-data/fhvhv_tripdata_2024-01.parquet
    curl -L -o data\raw\fhvhv_tripdata_2024-02.parquet https://d37ci6vzurychx.cloudfront.net/trip-data/fhvhv_tripdata_2024-02.parquet
    ```
    
    1. url 
    
    ```sql
    https://d37ci6vzurychx.cloudfront.net/trip-data/fhvhv_tripdata_2024-01.parquet
    https://d37ci6vzurychx.cloudfront.net/trip-data/fhvhv_tripdata_2024-02.parquet
    ```
    
- 4. 실행 순서 & 결과(표준 출력 원문)
    
    ```bash
    python module1_preprocessing/preprocess.py --months 2024-01 2024-02 
    구역별 0건 구간 비율 요약
     count    263.000000
    mean       0.399860
    std        0.170244
    min        0.001388
    25%        0.296669
    50%        0.483692
    75%        0.484039
    max        0.999653
    Name: pickups, dtype: float64
    saved: 757966 demand rows, 757966 dropoff rows
    
    python module2_prediction/predict.py
             target unit           model       MAE      RMSE
    0       pickups    건  seasonal_naive  0.479300  1.164760
    1       pickups    건         xgboost  0.557721  0.922235
    2  avg_wait_min    분  seasonal_naive  1.845392  2.582414
    3  avg_wait_min    분         xgboost  1.290058  1.844613
             target                     stage       MAE      RMSE
    0       pickups                    before  0.536752  0.906863
    1       pickups   after depth=7, lambda=1  0.554911  0.924142
    2  avg_wait_min                    before  1.299011  1.863595
    3  avg_wait_min  after depth=7, lambda=50  1.299287  1.862553
    
    python module3_incentive/incentive.py --decision-time "2024-02-21 18:00"
         zone_id  pred_demand  supply  ...  shortage_after_low  shortage_after_high      interval_start
    1          2     4.177728       1  ...            1.870207                  0.0 2024-02-21 18:00:00
    11        12     8.039856       5  ...            1.789065                  0.0 2024-02-21 18:00:00
    137      138     3.638892       1  ...            1.553083                  0.0 2024-02-21 18:00:00
    111      112     2.329640       0  ...            1.371077                  0.0 2024-02-21 18:00:00
    257      258     1.781447       0  ...            1.048446                  0.0 2024-02-21 18:00:00
    141      142     1.768864       0  ...            1.041040                  0.0 2024-02-21 18:00:00
    92        93     1.646662       0  ...            0.969120                  0.0 2024-02-21 18:00:00
    47        48     1.342788       0  ...            0.790279                  0.0 2024-02-21 18:00:00
    103      104     0.942938       0  ...            0.554953                  0.0 2024-02-21 18:00:00
    185      186     0.905287       0  ...            0.532794                  0.0 2024-02-21 18:00:00
    
    [10 rows x 10 columns]
      scenario   rate  city_shortage_before  city_shortage_after  drivers_moved_in  drivers_moved_out
    0      low  0.002             48.606924            28.606924         20.000000          20.000000
    1     high  0.010             48.606924             0.000000         48.606924          48.606924
    ```
