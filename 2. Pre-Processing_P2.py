import re
import pandas as pd

df = pd.read_csv("Dataset_Bali_Preprocessed_2024_2025.csv")

# 1. Rapikan Nama_Objek agar _P2 / _P3 menyatu jadi 30 objek unik
df["Nama_Objek"] = df["Nama_Objek"].str.replace(r"_P\d+$", "", regex=True)

# 2. Bersihkan sisa emoji & tanda baca Unicode dari Teks_Bersih
def bersihkan_unicode(teks):
    teks = re.sub(r'[^a-z\s]', ' ', str(teks))
    tokens = [t for t in teks.split() if len(t) > 2]
    return " ".join(tokens)

df["Teks_Bersih"] = df["Teks_Bersih"].apply(bersihkan_unicode)

# 3. Hapus baris kosong & 2 duplikat tersisa
df = df[df["Teks_Bersih"].str.strip() != ""]
df = df.drop_duplicates(subset=["Nama Pengguna", "Teks Ulasan Mentah"]).reset_index(drop=True)

df.to_csv("Dataset_Bali_Preprocessed_Final_2024_2025.csv", index=False, encoding="utf-8")
print(f"Selesai! Total baris: {len(df)} | Objek unik: {df['Nama_Objek'].nunique()}")