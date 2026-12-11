import pandas as pd

df = pd.read_csv("Dataset_Bali_With_Topics.csv")

label_topik = {
    1: "Atraksi Wisata & Budaya",
    2: "Kuliner & Menu Makanan",
    3: "Reservasi & Manajemen Layanan",
    4: "Rekreasi Pantai & Kolam",
    5: "Keramahan & Apresiasi Umum",
    6: "Fasilitas & Kondisi Kamar",
    7: "Pengalaman Menginap & Lokasi",
    8: "Pengalaman Spesial & Relaksasi",
    9: "Kualitas Layanan & Rekomendasi Restoran",
    10: "Wisata Keluarga & Taman Air"
}

df["Topic_Label"] = df["Dominant_Topic"].map(label_topik)
df.to_csv("Dataset_Bali_With_Topics_K10.csv", index=False, encoding="utf-8")
print(df["Topic_Label"].value_counts())