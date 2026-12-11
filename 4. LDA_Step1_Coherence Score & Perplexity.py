import pandas as pd
import matplotlib.pyplot as plt
from gensim import corpora
from gensim.models import LdaModel, CoherenceModel

if __name__ == '__main__':
    # 1. Muat dataset hasil preprocessing
    # Ganti nama file jika Anda sudah menjalankan skrip pembersihan Unicode
    df = pd.read_csv("Dataset_Bali_Preprocessed_Final_Clean_NoMgmt.csv")
    df = df.dropna(subset=["Teks_Bersih"])

    # Ubah string teks bersih menjadi list of tokens
    texts = [str(doc).split() for doc in df["Teks_Bersih"]]

    # 2. Bangun Dictionary & Document-Term Matrix (BoW)
    dictionary = corpora.Dictionary(texts)
    # Filter kata terlalu jarang (< 5 dokumen) & terlalu umum (> 50% dokumen)
    dictionary.filter_extremes(no_below=5, no_above=0.5)
    corpus = [dictionary.doc2bow(text) for text in texts]

    print(f"Jumlah dokumen: {len(corpus)} | Jumlah kata unik di kamus: {len(dictionary)}")

    # 3. Evaluasi K = 2 sampai K = 15
    k_values = range(2, 16)
    coherence_scores = []
    perplexity_scores = []

    print("\nMemulai pencarian jumlah topik optimal...")
    for k in k_values:
        lda_model = LdaModel(
            corpus=corpus,
            id2word=dictionary,
            num_topics=k,
            random_state=42,
            passes=10,
            alpha='auto',
            per_word_topics=True
        )
        
        # Hitung Perplexity (semakin rendah semakin baik)
        perplexity = lda_model.log_perplexity(corpus)
        perplexity_scores.append(perplexity)
        
        # Hitung Coherence Score Cv (semakin tinggi semakin baik)
        coherence_model = CoherenceModel(
            model=lda_model,
            texts=texts,
            dictionary=dictionary,
            coherence='c_v',
            processes=1 
        )
        coherence = coherence_model.get_coherence()
        coherence_scores.append(coherence)
        
        print(f"K = {k:2d} | Coherence (Cv): {coherence:.4f} | Log Perplexity: {perplexity:.4f}")

    # 4. Plot Grafik Evaluasi untuk Bab 4 Skripsi
    fig, ax1 = plt.subplots(figsize=(10, 5))

    ax1.set_xlabel("Jumlah Topik (K)")
    ax1.set_ylabel("Coherence Score (Cv)", color="tab:blue")
    ax1.plot(k_values, coherence_scores, marker="o", color="tab:blue", label="Coherence (Cv)")
    ax1.tick_params(axis="y", labelcolor="tab:blue")

    ax2 = ax1.twinx()
    ax2.set_ylabel("Log Perplexity", color="tab:red")
    ax2.plot(k_values, perplexity_scores, marker="s", linestyle="--", color="tab:red", label="Log Perplexity")
    ax2.tick_params(axis="y", labelcolor="tab:red")

    plt.title("Evaluasi Model LDA: Coherence Score vs Log Perplexity")
    plt.xticks(k_values)
    fig.tight_layout()
    plt.savefig("Grafik_Evaluasi_LDA.png", dpi=300)
    plt.show()