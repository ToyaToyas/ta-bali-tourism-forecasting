import pandas as pd
import pyLDAvis
import pyLDAvis.gensim_models as gensimvis
from gensim import corpora
from gensim.models import LdaModel

if __name__ == '__main__':
    K_OPTIMAL = 10  # <-- GANTI dengan nilai K terbaik dari hasil Skrip 1

    df = pd.read_csv("Dataset_Bali_Preprocessed_Final_Clean_NoMgmt.csv")
    df = df.dropna(subset=["Teks_Bersih"]).reset_index(drop=True)
    texts = [str(doc).split() for doc in df["Teks_Bersih"]]

    dictionary = corpora.Dictionary(texts)
    dictionary.filter_extremes(no_below=5, no_above=0.5)
    corpus = [dictionary.doc2bow(text) for text in texts]

    # 1. Latih Model LDA Optimal
    lda_optimal = LdaModel(
        corpus=corpus,
        id2word=dictionary,
        num_topics=K_OPTIMAL,
        random_state=42,
        passes=15,
        alpha='auto',
        per_word_topics=True
    )

    # 2. Cetak 10 Kata Kunci Dominan per Topik (untuk Interpretasi Kualitatif)
    print("\n=== KATA KUNCI DOMINAN PER TOPIK ===")
    for idx, topic in lda_optimal.print_topics(num_words=10):
        print(f"Topik {idx + 1}: {topic}\n")

    # 3. Simpan Visualisasi Interaktif pyLDAvis ke file HTML
    vis_data = gensimvis.prepare(lda_optimal, corpus, dictionary)
    pyLDAvis.save_html(vis_data, "Visualisasi_pyLDAvis_Bali.html")
    print("Visualisasi pyLDAvis disimpan ke: Visualisasi_pyLDAvis_Bali.html")

    # 4. Petakan Dominant Topic ke Setiap Ulasan (Sesuai Tabel 3.1 Proposal)
    dominant_topics = []
    topic_probs = []

    for doc_bow in corpus:
        topic_dist = lda_optimal.get_document_topics(doc_bow)
        # Ambil topik dengan probabilitas tertinggi
        top_topic = max(topic_dist, key=lambda x: x[1])
        dominant_topics.append(top_topic[0] + 1)  # ID Topik mulai dari 1
        topic_probs.append(round(top_topic[1], 4))

    df["Dominant_Topic"] = dominant_topics
    df["Topic_Prob"] = topic_probs

    # Simpan dataset yang sudah teranotasi topik
    output_file = "Dataset_Bali_With_Topics.csv"
    df.to_csv(output_file, index=False, encoding="utf-8")
    print(f"Dataset dengan Dominant Topic disimpan ke: {output_file}")