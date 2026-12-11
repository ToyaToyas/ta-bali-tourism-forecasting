import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# 1. Baca langsung dari file CSV (ganti nama file jika ingin pakai yang sudah bersih tanpa management response)
file_csv = "Dataset_Bali_Preprocessed_2024_2025.csv"
df = pd.read_csv(file_csv)

# 2. Hitung distribusi rating secara dinamis (pastikan urutan 1 sampai 5 lengkap)
rating_counts = df["Rating"].round().astype(int).value_counts().reindex([1, 2, 3, 4, 5], fill_value=0)

ratings = [f"Rating {r}" for r in rating_counts.index]
counts = rating_counts.values
total = counts.sum()
percentages = (counts / total) * 100

# Hitung persentase per kategori sentimen untuk legenda secara otomatis
pct_neg = percentages[0] + percentages[1]
pct_net = percentages[2]
pct_pos = percentages[3] + percentages[4]

# 3. Buat Bar Chart
colors = ["#D9534F", "#D9534F", "#F0AD4E", "#2E86AB", "#2E86AB"]
fig, ax = plt.subplots(figsize=(9, 5.5))

bars = ax.bar(ratings, counts, color=colors, width=0.58, edgecolor="black", linewidth=0.6, zorder=3)

# Label jumlah dan persentase di atas setiap batang
for bar, count, pct in zip(bars, counts, percentages):
    count_str = f"{count:,}".replace(",", ".")
    pct_str = f"{pct:.2f}%".replace(".", ",")
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + (max(counts) * 0.02),
        f"{count_str}\n({pct_str})",
        ha="center",
        va="bottom",
        fontsize=9.5,
        fontweight="bold",
        color="#222222"
    )

# Format sumbu & tampilan akademis
ax.set_title("Distribusi Skor Rating Ulasan Wisatawan Bali (2024–2025)", fontsize=13, fontweight="bold", pad=15)
ax.set_xlabel("Skor Rating TripAdvisor", fontsize=11, labelpad=10)
ax.set_ylabel("Jumlah Ulasan", fontsize=11, labelpad=10)
ax.set_ylim(0, max(counts) * 1.18)

ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{int(x):,}".replace(",", ".")))
ax.grid(axis="y", linestyle="--", alpha=0.5, zorder=0)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

# Legenda dinamis
legend_elements = [
    Patch(facecolor="#D9534F", edgecolor="black", label=f"Negatif (Rating 1–2): {pct_neg:.2f}%".replace(".", ",")),
    Patch(facecolor="#F0AD4E", edgecolor="black", label=f"Netral (Rating 3): {pct_net:.2f}%".replace(".", ",")),
    Patch(facecolor="#2E86AB", edgecolor="black", label=f"Positif (Rating 4–5): {pct_pos:.2f}%".replace(".", ","))
]
ax.legend(handles=legend_elements, loc="upper left", frameon=True, fontsize=9.5)

plt.tight_layout()
plt.savefig("Grafik_Distribusi_Rating_Tabel4_1.png", dpi=300, bbox_inches="tight")
plt.show()