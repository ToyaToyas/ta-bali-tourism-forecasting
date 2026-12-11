import os
import glob
import re
import string
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer, WordNetLemmatizer

# Unduh resource NLTK (cukup dijalankan sekali)
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')
nltk.download('wordnet')

# ==========================================
# TAHAP 0: GABUNGKAN 30 FILE CSV (DATA MENTAH)
# ==========================================
folder_csv = r"D:\TA\Dataset"  # Sesuaikan dengan lokasi folder 30 CSV Anda
semua_file = glob.glob(os.path.join(folder_csv, "*.csv"))

list_df = []
for file in semua_file:
    df_temp = pd.read_csv(file)
    # Simpan nama file sebagai metadata nama objek (Hotel / Restoran / Atraksi)
    df_temp["Nama_Objek"] = os.path.splitext(os.path.basename(file))[0]
    list_df.append(df_temp)

df = pd.concat(list_df, ignore_index=True)
df = df.dropna(subset=["Teks Ulasan Mentah"])
df = df.drop_duplicates(subset=["Nama Pengguna", "Tanggal", "Teks Ulasan Mentah"]).reset_index(drop=True)
print(f"Total ulasan mentah unik dari {len(semua_file)} file: {len(df)}")

# ==========================================
# INISIALISASI ALAT PREPROCESSING
# ==========================================
stop_words_en = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()
stemmer = PorterStemmer()

# Daftar Irrelevant Words (Domain-specific noise)
# Bisa ditambah lagi setelah melihat kata paling sering muncul dari eksplorasi data
irrelevant_words = {
    'bali', 'ubud', 'kuta', 'seminyak', 'canggu', 'nusa', 'dua', 'sanur',
    'denpasar', 'badung', 'jimbaran', 'uluwatu', 'legian', 'indonesia',
    'hotel', 'resort', 'restaurant', 'warung', 'place', 'tripadvisor'
}

# ==========================================
# PIPELINE PREPROCESSING (SESUAI GAMBAR 3.3)
# ==========================================
def preprocessing_proposal(teks):
    teks = str(teks)
    
    # (Pra-bersih URL agar tidak pecah jadi teks acak saat punctuation removal)
    teks = re.sub(r'http\S+|www\S+', ' ', teks)
    
    # 1. Lowercasing
    teks = teks.lower()
    
    # 2. Punctuation Removal (menghapus tanda baca standar & angka)
    teks = teks.translate(str.maketrans(string.punctuation, ' ' * len(string.punctuation)))
    teks = re.sub(r'\d+', ' ', teks)
    
    # 3. Stop Word Removal (daftar standar NLTK)
    kata_tanpa_stopword = [kata for kata in teks.split() if kata not in stop_words_en]
    teks_tanpa_stopword = " ".join(kata_tanpa_stopword)
    
    # 4. Tokenization
    tokens = word_tokenize(teks_tanpa_stopword)
    
    # 5. Stemming & Lemmatization (Lemmatization -> Porter Stemmer)
    tokens_norm = [stemmer.stem(lemmatizer.lemmatize(token)) for token in tokens]
    
    # 6. N-Char Removal (N = 2, hapus token dengan panjang <= 2)
    tokens_nchar = [token for token in tokens_norm if len(token) > 2]
    
    # 7. Irrelevant Words Removal (hapus nama tempat/noise spesifik)
    # Cek terhadap bentuk asli maupun bentuk stem dari irrelevant_words
    irrelevant_stemmed = {stemmer.stem(w) for w in irrelevant_words} | irrelevant_words
    tokens_final = [token for token in tokens_nchar if token not in irrelevant_stemmed]
    
    return " ".join(tokens_final)

print("Menjalankan pipeline preprocessing...")
df["Teks_Bersih"] = df["Teks Ulasan Mentah"].apply(preprocessing_proposal)

# Hapus baris yang menjadi kosong setelah dibersihkan
df = df[df["Teks_Bersih"].str.strip() != ""].reset_index(drop=True)

# ==========================================
# SIMPAN HASIL PREPROCESSING
# ==========================================
output_file = "Dataset_Bali_Preprocessed_2024_2025.csv"
df.to_csv(output_file, index=False, encoding='utf-8')
print(f"SELESAI! Total {len(df)} ulasan bersih disimpan ke: {output_file}")

# Cek 5 sampel hasil sebelum & sesudah
print("\nContoh hasil preprocessing:")
print(df[["Teks Ulasan Mentah", "Teks_Bersih"]].head())