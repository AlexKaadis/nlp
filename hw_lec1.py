import marimo

__generated_with = "0.24.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import gensim.downloader as api
    import time
    from gensim.models import Word2Vec
    import matplotlib.pyplot as plt
    from sklearn.manifold import TSNE
    from matplotlib.colors import CSS4_COLORS
    import numpy as np

    return CSS4_COLORS, TSNE, Word2Vec, api, mo, np, plt, time


@app.cell
def _(api, mo):
    corpus = api.load("text8")
    first_fragment = next(iter(corpus))
    sample = first_fragment[:50]
    mo.md("```text\n" + " ".join(sample) + "\n```")
    return (corpus,)


@app.cell
def _(Word2Vec, corpus, time):
    corpus_type = type(corpus).__name__
    training_start = time.perf_counter()
    model = Word2Vec(
        sentences=corpus,
        vector_size=100,
        window=5,
        min_count=5,
        workers=4,
        sg=1,
        epochs=5,
        seed=42,
    )
    training_time = time.perf_counter() - training_start
    return model, training_time


@app.cell
def _(model):
    vocab_size = len(model.wv)
    embedding_dim = model.wv.vector_size
    return embedding_dim, vocab_size


@app.cell
def _(embedding_dim, mo, training_time, vocab_size):
    mo.md(f"""
    **Размер словаря:** {vocab_size:,} слов
    **Размерность эмбеддинга:** {embedding_dim}
    **Время обучения:** {training_time:.1f} с
    """)
    return


@app.cell
def _(model):
    example = "king"
    nearest_words = model.wv.most_similar(example, topn=10)
    return (nearest_words,)


@app.cell
def _(nearest_words):
    print(nearest_words)
    return


@app.cell
def _(model):
    king_vector = model.wv["king"]
    king_vector_preview = king_vector[:10]
    king_vector_preview
    return


@app.cell
def _(TSNE, model):
    tsne_words = model.wv.index_to_key[:1000]
    tsne_vectors = model.wv[tsne_words]
    tsne = TSNE(
        n_components=2,
        perplexity=30,
        init="pca",
        learning_rate="auto",
        random_state=42,
    )
    embeddings_2d = tsne.fit_transform(tsne_vectors)
    return embeddings_2d, tsne_words


@app.cell
def _(embeddings_2d, plt, tsne_words):
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.scatter(
        embeddings_2d[:, 0],
        embeddings_2d[:, 1],
        s=12,
        alpha=0.6,
    )
    for i in range(0, len(tsne_words), 40):
        ax.annotate(tsne_words[i], (embeddings_2d[i, 0], embeddings_2d[i, 1]), fontsize=8)
    ax.set_title("t-SNE map of Word2Vec embeddings")
    ax.set_xlabel("t-SNE component 1")
    ax.set_ylabel("t-SNE component 2")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig
    return


@app.cell
def _(CSS4_COLORS, model):
    color_words = [
        color
        for color in CSS4_COLORS.keys()
        if color.isalpha() and color in model.wv
    ]
    print("Цвета, найденные в словаре Word2Vec:")
    print(color_words)
    return (color_words,)


@app.cell
def _(color_words, tsne_words):
    colors_on_map = [color for color in color_words if color in tsne_words]
    color_indices = [tsne_words.index(color) for color in colors_on_map]
    print("Цвета на t-SNE карте:")
    print(colors_on_map)
    return color_indices, colors_on_map


@app.cell
def _(color_indices, colors_on_map, embeddings_2d, plt):
    fig_colors, ax_colors = plt.subplots(figsize=(10, 8))
    ax_colors.scatter(
        embeddings_2d[:, 0],
        embeddings_2d[:, 1],
        s=12,
        alpha=0.25,
    )
    ax_colors.scatter(
        embeddings_2d[color_indices, 0],
        embeddings_2d[color_indices, 1],
        s=60,
        marker="x",
        label="Colors",
    )
    for idx, color in zip(color_indices, colors_on_map):
        ax_colors.annotate(color, (embeddings_2d[idx, 0], embeddings_2d[idx, 1]), fontsize=9)
    ax_colors.set_title("Color words on the t-SNE map")
    ax_colors.set_xlabel("t-SNE component 1")
    ax_colors.set_ylabel("t-SNE component 2")
    ax_colors.grid(alpha=0.2)
    ax_colors.legend()
    fig_colors.tight_layout()
    fig_colors
    return


@app.cell
def _(np):
    def mean_pairwise_cosine_distance(vectors):
        vectors = np.asarray(vectors, dtype=np.float64)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        normalized = vectors / norms
        n = len(normalized)
        vector_sum = normalized.sum(axis=0)
        mean_similarity = (np.dot(vector_sum, vector_sum) - n) / (n * (n - 1))
        return 1.0 - mean_similarity

    return (mean_pairwise_cosine_distance,)


@app.cell
def _(color_words, mean_pairwise_cosine_distance, model):
    color_vectors = model.wv[color_words]
    all_vectors = model.wv.vectors
    mean_color_distance = mean_pairwise_cosine_distance(color_vectors)
    mean_all_distance = mean_pairwise_cosine_distance(all_vectors)
    distance_ratio = mean_color_distance / mean_all_distance
    return distance_ratio, mean_all_distance, mean_color_distance


@app.cell
def _(color_words, distance_ratio, mean_all_distance, mean_color_distance):
    print(f"Количество цветов: {len(color_words)}")
    print(f"Среднее расстояние между цветами: {mean_color_distance:.4f}")
    print(f"Среднее расстояние между всеми словами: {mean_all_distance:.4f}")
    print(f"Отношение: {distance_ratio:.4f}")
    return


if __name__ == "__main__":
    app.run()
