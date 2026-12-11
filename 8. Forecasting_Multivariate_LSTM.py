import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, SimpleRNN, Dense, Dropout, Flatten
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam
tf.keras.utils.set_random_seed(42)
tf.config.experimental.enable_op_determinism()

# ==========================================
# 1. AGREGASI DERET WAKTU PER TOPIK (TABEL 3.3)
# ==========================================
df = pd.read_csv("Dataset_Bali_With_Topics_Sentiment.csv")
df["Tanggal"] = pd.to_datetime(df["Tanggal"])

FREQ = "ME"
LOOK_BACK = 2  # Diubah ke 2 agar sampel latih lebih banyak

df["Periode"] = df["Tanggal"].dt.to_period("M" if FREQ == "ME" else "W").dt.to_timestamp()

sent_pivot = df.pivot_table(index="Periode", columns="Dominant_Topic", values="Sentiment_Score", aggfunc="mean")
vol_pivot = df.pivot_table(index="Periode", columns="Dominant_Topic", values="Sentiment_Score", aggfunc="count")

full_range = pd.date_range(start=df["Periode"].min(), end=df["Periode"].max(), freq="MS" if FREQ == "ME" else "W-MON")
sent_pivot = sent_pivot.reindex(full_range)
vol_pivot = vol_pivot.reindex(full_range)

# Imputasi sesuai Bab 3.2.6: Forward Fill untuk Sentimen, 0 untuk Volume
sent_pivot = sent_pivot.ffill().bfill()
vol_pivot = vol_pivot.fillna(0)

sent_pivot.columns = [f"T{c}" for c in sent_pivot.columns]
vol_pivot.columns = [f"VolumeT{c}" for c in vol_pivot.columns]

df_ts = pd.concat([sent_pivot, vol_pivot], axis=1)
df_ts.index.name = "Tanggal"
df_ts.to_csv("Dataset_Multivariate_TimeSeries.csv")
print(f"Tabel Deret Waktu Multivariat terbentuk: {df_ts.shape} (Periode x Fitur)")

# ==========================================
# 2. TRANSFORMASI LOG1P, NORMALISASI MINMAX, & SLIDING WINDOW
# ==========================================
df_ts_proc = df_ts.copy()
df_ts_proc.iloc[:, 10:] = np.log1p(df_ts_proc.iloc[:, 10:])

scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(df_ts_proc.values)

def create_sliding_window(data, look_back=2):
    X, y = [], []
    for i in range(len(data) - look_back):
        X.append(data[i : i + look_back, :])
        y.append(data[i + look_back, :])
    return np.array(X), np.array(y)

X, y = create_sliding_window(scaled_data, LOOK_BACK)

split_idx = int(len(X) * 0.8)
X_train, X_test = X[:split_idx], X[split_idx:]
y_train, y_test = y[:split_idx], y[split_idx:]
n_features = X.shape[2]

print(f"\nTrain samples: {len(X_train)} | Test samples: {len(X_test)} | Features: {n_features}")

# ==========================================
# 3. FUNGSI METRIK EVALUASI (RMSE, MAPE, MASE)
# ==========================================
def hitung_metrik(y_true, y_pred, y_train_actual):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    
    mask = y_true != 0
    mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    
    mae_model = np.mean(np.abs(y_true - y_pred))
    mae_naive = np.mean(np.abs(np.diff(y_train_actual, axis=0)))
    mase = mae_model / mae_naive if mae_naive != 0 else np.nan
    return rmse, mape, mase

# ==========================================
# 4. ARSITEKTUR MODEL (MLP, SIMPLE RNN, STACKED LSTM)
# ==========================================
def build_mlp_ts():
    model = Sequential([
        Flatten(input_shape=(LOOK_BACK, n_features)),
        Dense(64, activation="relu"),
        Dropout(0.2),
        Dense(32, activation="relu"),
        Dense(n_features)
    ], name="MLP_Forecast")
    model.compile(optimizer="adam", loss="mse")
    return model

def build_rnn_ts():
    model = Sequential([
        SimpleRNN(64, input_shape=(LOOK_BACK, n_features), dropout=0.2),
        Dense(32, activation="relu"),
        Dense(n_features)
    ], name="SimpleRNN_Forecast")
    model.compile(optimizer="adam", loss="mse")
    return model

def build_stacked_lstm():
    model = Sequential([
        LSTM(32, return_sequences=True, input_shape=(LOOK_BACK, n_features), dropout=0.1),
        LSTM(16, return_sequences=False, dropout=0.1),
        Dense(n_features)
    ], name="Multivariate_Stacked_LSTM")
    model.compile(optimizer=Adam(learning_rate=0.005), loss="mse")
    return model

# ==========================================
# 5. PELATIHAN, DENORMALISASI, & EVALUASI
# ==========================================
models = {
    "MLP": build_mlp_ts(),
    "Simple RNN": build_rnn_ts(),
    "Multivariate Stacked LSTM": build_stacked_lstm()
}



# Denormalisasi & kembalikan skala log1p -> asli untuk y_train dan y_test
y_train_inv = scaler.inverse_transform(y_train)
y_train_inv[:, 10:] = np.expm1(np.clip(y_train_inv[:, 10:], 0, None))

y_test_inv = scaler.inverse_transform(y_test)
y_test_inv[:, 10:] = np.expm1(np.clip(y_test_inv[:, 10:], 0, None))

hasil_eval = []
prediksi_dict = {}

for nama, model in models.items():
    print(f"\nMelatih {nama}...")
    early_stop = EarlyStopping(monitor="val_loss", patience=25, restore_best_weights=True)
    model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=150,
        batch_size=4,
        callbacks=[early_stop],
        verbose=0
    )
    
    y_pred_scaled = model.predict(X_test, verbose=0)
    y_pred_inv = scaler.inverse_transform(y_pred_scaled)
    
    # Sentimen di [0, 1], Volume dikembalikan dari skala log1p -> asli
    y_pred_inv[:, :10] = np.clip(y_pred_inv[:, :10], 0, 1)
    y_pred_inv[:, 10:] = np.expm1(np.clip(y_pred_inv[:, 10:], 0, None))
    prediksi_dict[nama] = y_pred_inv
    
    rmse_s, mape_s, mase_s = hitung_metrik(y_test_inv[:, :10], y_pred_inv[:, :10], y_train_inv[:, :10])
    rmse_v, mape_v, mase_v = hitung_metrik(y_test_inv[:, 10:], y_pred_inv[:, 10:], y_train_inv[:, 10:])
    
    hasil_eval.append({
        "Model": nama,
        "RMSE_Sentimen": round(rmse_s, 4),
        "MAPE_Sentimen (%)": round(mape_s, 2),
        "MASE_Sentimen": round(mase_s, 4),
        "RMSE_Volume": round(rmse_v, 2),
        "MAPE_Volume (%)": round(mape_v, 2),
        "MASE_Volume": round(mase_v, 4)
    })

df_hasil = pd.DataFrame(hasil_eval)
print("\n=== TABEL EVALUASI MODEL PREDIKSI (BAB 3.2.7) ===")
print(df_hasil.to_string(index=False))
df_hasil.to_csv("Evaluasi_Model_Forecasting.csv", index=False)

models["Multivariate Stacked LSTM"].save("Model_Multivariate_Stacked_LSTM.keras")

# ==========================================
# 6. VISUALISASI AKTUAL VS PREDIKSI (TOPIK 9)
# ==========================================
test_dates = df_ts.index[LOOK_BACK + split_idx :]
topik_idx = 8  # Topik 9 (Kualitas Layanan & Rekomendasi Restoran)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Plot Sentimen
axes[0].plot(test_dates, y_test_inv[:, topik_idx], marker="o", label="Aktual", linewidth=2, color="black")
for nama, pred in prediksi_dict.items():
    axes[0].plot(test_dates, pred[:, topik_idx], marker="s", linestyle="--", label=nama)
axes[0].set_title("Prediksi Skor Sentimen - Topik 9")
axes[0].set_ylabel("Rata-rata Skor Sentimen")
axes[0].set_ylim(0.85, 1.01)  # Mencegah efek zoom ekstrem
axes[0].xaxis.set_major_locator(mdates.MonthLocator())
axes[0].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
axes[0].legend()
axes[0].grid(True, linestyle="--", alpha=0.4)

# Plot Volume
axes[1].plot(test_dates, y_test_inv[:, topik_idx + 10], marker="o", label="Aktual", linewidth=2, color="black")
for nama, pred in prediksi_dict.items():
    axes[1].plot(test_dates, pred[:, topik_idx + 10], marker="s", linestyle="--", label=nama)
axes[1].set_title("Prediksi Volume Ulasan - Topik 9")
axes[1].set_ylabel("Jumlah Ulasan")
axes[1].xaxis.set_major_locator(mdates.MonthLocator())
axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
axes[1].legend()
axes[1].grid(True, linestyle="--", alpha=0.4)

plt.tight_layout()
plt.savefig("Grafik_Aktual_vs_Prediksi_Topik9.png", dpi=300)
plt.show()