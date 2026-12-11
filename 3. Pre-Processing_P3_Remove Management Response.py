import pandas as pd

df = pd.read_csv("Dataset_Bali_Preprocessed_Final_2024_2025.csv")

# Pola awal kalimat balasan manajemen/admin TripAdvisor
mgmt_pattern = (
    r'^(?:dear\s+(?:our\s+)?(?:valued\s+)?guest|dear\s+|'
    r'tamu\s+kami\s+yang\s+terhormat|'
    r'thank\s+you\s+for\s+(?:choosing|visiting|sharing\s+your)|'
    r'halo\s+|salam\s+hangat|warm\s+greetings)'
)

is_mgmt = df["Teks Ulasan Mentah"].astype(str).str.strip().str.lower().str.contains(mgmt_pattern, regex=True)

print(f"Baris balasan manajemen yang dibuang: {is_mgmt.sum()}")
df_clean = df[~is_mgmt].reset_index(drop=True)
print(f"Sisa ulasan murni wisatawan: {len(df_clean)}")

df_clean.to_csv("Dataset_Bali_Preprocessed_Final_Clean_NoMgmt.csv", index=False, encoding="utf-8")