import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error
from statsmodels.tsa.holtwinters import ExponentialSmoothing

# 1. Muat tabel deret waktu multivariat yang sudah terbentuk
df_ts = pd.read_csv("Dataset_Multivariate_TimeSeries.csv", index_col="Tanggal", parse_dates=True)

LOOK_BACK = 2
total_samples = len(df_ts) - LOOK_BACK          # 24 - 2 = 22
split_idx = int(total_samples * 0.8)            # 17
hw_train_end = LOOK_BACK + split_idx            # 19 bulan latih (Jan 2024 - Jul 2025)

# Data latih & uji yang persis sama dengan skrip Deep Learning
y_train_actual = df_ts.iloc[LOOK_BACK:hw_train_end].values
y_test_actual = df_ts.iloc[hw_train_end:].values
n_test, n_features = y_test_actual.shape

# 2. Latih Holt-Winters untuk masing-masing dari 20 fitur
hw_preds = np.zeros((n_test, n_features))

for col_idx in range(n_features):
    series_train = df_ts.iloc[:hw_train_end, col_idx].values
    try:
        hw_model = ExponentialSmoothing(
            series_train,
            trend="add",
            damped_trend=True,
            seasonal="add",
            seasonal_periods=6
        ).fit(optimized=True)
        forecast = hw_model.forecast(n_test)
    except Exception:
        hw_model = ExponentialSmoothing(
            series_train,
            trend="add",
            damped_trend=True,
            seasonal=None
        ).fit(optimized=True)
        forecast = hw_model.forecast(n_test)
    hw_preds[:, col_idx] = forecast

# Batasi rentang nilai (Sentimen [0, 1], Volume >= 0)
hw_preds[:, :10] = np.clip(hw_preds[:, :10], 0, 1)
hw_preds[:, 10:] = np.clip(hw_preds[:, 10:], 0, None)

# 3. Hitung metrik evaluasi (identik dengan skrip sebelumnya)
def hitung_metrik(y_true, y_pred, y_train_ref):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mask = y_true != 0
    mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    mae_model = np.mean(np.abs(y_true - y_pred))
    mae_naive = np.mean(np.abs(np.diff(y_train_ref, axis=0)))
    mase = mae_model / mae_naive if mae_naive != 0 else np.nan
    return rmse, mape, mase

rmse_s, mape_s, mase_s = hitung_metrik(y_test_actual[:, :10], hw_preds[:, :10], y_train_actual[:, :10])
rmse_v, mape_v, mase_v = hitung_metrik(y_test_actual[:, 10:], hw_preds[:, 10:], y_train_actual[:, 10:])

hasil_hw = pd.DataFrame([{
    "Model": "Holt-Winters",
    "RMSE_Sentimen": round(rmse_s, 4),
    "MAPE_Sentimen (%)": round(mape_s, 2),
    "MASE_Sentimen": round(mase_s, 4),
    "RMSE_Volume": round(rmse_v, 2),
    "MAPE_Volume (%)": round(mape_v, 2),
    "MASE_Volume": round(mase_v, 4)
}])

print("=== HASIL EVALUASI HOLT-WINTERS ===")
print(hasil_hw.to_string(index=False))