import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from gensim.models import Word2Vec
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, precision_score, recall_score, f1_score
)

import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Embedding, LSTM, SimpleRNN, Dense, Dropout, GlobalAveragePooling1D
)
from tensorflow.keras.callbacks import EarlyStopping

# Set seed agar hasil konsisten
np.random.seed(42)
tf.random.set_seed(42)

# ==========================================
# 1. MUAT DATASET & PELABELAN BERDASARKAN RATING
# ==========================================
df = pd.read_csv("Dataset_Bali_With_Topics_K10.csv")
df = df.dropna(subset=["Teks_Bersih"]).reset_index(drop=True)

# Filter data berlabel tegas untuk training/validasi (Rating 4-5 = 1, Rating 1-2 = 0)
df_train_val = df[df["Rating"].isin([1.0, 2.0, 4.0, 5.0])].copy()
df_train_val["Label"] = df_train_val["Rating"].apply(lambda r: 1 if r >= 4.0 else 0)

print("Distribusi Kelas Pelatihan (0=Negatif, 1=Positif):")
print(df_train_val["Label"].value_counts())

# ==========================================
# 2. TOKENISASI, PADDING, & WORD2VEC EMBEDDING
# ==========================================
MAX_WORDS = 10000
MAX_LEN = 100
EMBEDDING_DIM = 100

# Latih Word2Vec pada seluruh korpus bersih
sentences = [str(text).split() for text in df["Teks_Bersih"]]
print("\nMelatih model Word2Vec...")
w2v_model = Word2Vec(
    sentences=sentences,
    vector_size=EMBEDDING_DIM,
    window=5,
    min_count=2,
    sg=1,  # Skip-gram (lebih baik untuk kata jarang)
    workers=4,
    seed=42
)

# Tokenizer Keras
tokenizer = Tokenizer(num_words=MAX_WORDS)
tokenizer.fit_on_texts(df["Teks_Bersih"].astype(str))

X_all_seq = tokenizer.texts_to_sequences(df["Teks_Bersih"].astype(str))
X_all_pad = pad_sequences(X_all_seq, maxlen=MAX_LEN, padding="pre", truncating="pre")

X_seq = tokenizer.texts_to_sequences(df_train_val["Teks_Bersih"].astype(str))
X_pad = pad_sequences(X_seq, maxlen=MAX_LEN, padding="pre", truncating="pre")
y = df_train_val["Label"].values

# Bangun Embedding Matrix dari Word2Vec
vocab_size = min(MAX_WORDS, len(tokenizer.word_index) + 1)
embedding_matrix = np.zeros((vocab_size, EMBEDDING_DIM))
for word, i in tokenizer.word_index.items():
    if i < vocab_size and word in w2v_model.wv:
        embedding_matrix[i] = w2v_model.wv[word]

# ==========================================
# 3. SPLIT DATA 80:20 (STRATIFIED) & CLASS WEIGHT
# ==========================================
X_train, X_val, y_train, y_val = train_test_split(
    X_pad, y, test_size=0.2, random_state=42, stratify=y
)

# Hitung bobot kelas untuk menangani imbalanced dataset
weights = compute_class_weight(class_weight="balanced", classes=np.unique(y_train), y=y_train)
# Ganti compute_class_weight otomatis dengan bobot yang lebih seimbang:
class_weights = {0: 4.0, 1: 1.0}
print(f"\nClass Weights: {class_weights}")

# ==========================================
# 4. DEFINISI 3 ARSITEKTUR MODEL (MLP, SIMPLE RNN, LSTM)
# ==========================================
def build_embedding_layer():
    return Embedding(
        input_dim=vocab_size,
        output_dim=EMBEDDING_DIM,
        weights=[embedding_matrix],
        input_length=MAX_LEN,
        mask_zero=True,
        trainable=True
    )

def build_mlp():
    model = Sequential([
        build_embedding_layer(),
        GlobalAveragePooling1D(),  # Non-sekuensial (rata-rata vektor kata)
        Dense(64, activation="relu"),
        Dropout(0.3),
        Dense(32, activation="relu"),
        Dense(1, activation="sigmoid")
    ], name="MLP")
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model

def build_simple_rnn():
    model = Sequential([
        build_embedding_layer(),
        SimpleRNN(64, dropout=0.2),
        Dense(32, activation="relu"),
        Dropout(0.3),
        Dense(1, activation="sigmoid")
    ], name="Simple_RNN")
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model

def build_lstm():
    model = Sequential([
        build_embedding_layer(),
        LSTM(64, dropout=0.2, recurrent_dropout=0.2),
        Dense(32, activation="relu"),
        Dropout(0.3),
        Dense(1, activation="sigmoid")
    ], name="LSTM")
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model

# ==========================================
# 5. PELATIHAN & EVALUASI KETIGA MODEL
# ==========================================
models = {
    "MLP": build_mlp(),
    "Simple RNN": build_simple_rnn(),
    "LSTM": build_lstm()
}

early_stop = EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)
hasil_evaluasi = []

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

for idx, (nama, model) in enumerate(models.items()):
    print(f"\n================ MELATIH MODEL: {nama} ================")
    model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=15,
        batch_size=64,
        class_weight=class_weights,
        callbacks=[early_stop],
        verbose=1
    )
    
    # Prediksi pada data validasi
    y_pred_prob = model.predict(X_val, verbose=0).ravel()
    y_pred = (y_pred_prob >= 0.5).astype(int)
    
    acc = accuracy_score(y_val, y_pred)
    prec = precision_score(y_val, y_pred, average="macro", zero_division=0)
    rec = recall_score(y_val, y_pred, average="macro", zero_division=0)
    f1 = f1_score(y_val, y_pred, average="macro", zero_division=0)
    
    hasil_evaluasi.append({
        "Model": nama,
        "Accuracy": round(acc, 4),
        "Precision (Macro)": round(prec, 4),
        "Recall (Macro)": round(rec, 4),
        "F1-Score (Macro)": round(f1, 4)
    })
    
    print(f"\nClassification Report ({nama}):")
    print(classification_report(y_val, y_pred, target_names=["Negatif", "Positif"], digits=4))
    
    # Plot Confusion Matrix
    cm = confusion_matrix(y_val, y_pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[idx],
                xticklabels=["Negatif", "Positif"], yticklabels=["Negatif", "Positif"])
    axes[idx].set_title(f"Confusion Matrix - {nama}")
    axes[idx].set_xlabel("Predicted")
    axes[idx].set_ylabel("Actual")

plt.tight_layout()
plt.savefig("Confusion_Matrix_Perbandingan_Sentimen.png", dpi=300)
plt.show()

df_eval = pd.DataFrame(hasil_evaluasi)
print("\n=== RINGKASAN EVALUASI MODEL SENTIMEN ===")
print(df_eval.to_string(index=False))
df_eval.to_csv("Evaluasi_Model_Sentimen.csv", index=False)

# ==========================================
# 6. INFERENSI PENUH DENGAN MODEL LSTM (TABEL 3.2)
# ==========================================
print("\nMenjalankan inferensi sentimen LSTM pada seluruh dataset...")
lstm_model = models["LSTM"]
all_probs = lstm_model.predict(X_all_pad, batch_size=128, verbose=1).ravel()

df["Sentiment_Score"] = np.round(all_probs, 4)
df["Kelas_Sentimen"] = np.where(df["Sentiment_Score"] >= 0.5, "Positif", "Negatif")

# Simpan Enriched Dataset & Model LSTM
output_csv = "Dataset_Bali_With_Topics_Sentiment.csv"
df.to_csv(output_csv, index=False, encoding="utf-8")
lstm_model.save("Model_LSTM_Sentiment.keras")

print(f"\nSELESAI! Enriched Dataset disimpan ke: {output_csv}")
print("Distribusi Kelas Sentimen Hasil Prediksi LSTM:")
print(df["Kelas_Sentimen"].value_counts())