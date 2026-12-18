import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import logging
    from pathlib import Path
    import numpy as np
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from sentence_transformers import SentenceTransformer

    return (
        Path,
        RecursiveCharacterTextSplitter,
        SentenceTransformer,
        logging,
        np,
    )


@app.cell
def _(Path, logging):
    MARKDOWN_DIR = Path("data")/"markdown"
    MODEL_NAME = "intfloat/multilingual-e5-small"
    CHUNK_SIZE = 1000
    CHUNK_OVERLAP = 150
    TOP_K = 10
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
    for logger_name in ("transformers", "huggingface_hub", "sentence_transformers", "tokenizers", "httpx"):
        logging.getLogger(logger_name).setLevel(logging.ERROR)
    logger = logging.getLogger(__name__)
    return CHUNK_OVERLAP, CHUNK_SIZE, MARKDOWN_DIR, MODEL_NAME, TOP_K, logger


@app.cell
def _(
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    MARKDOWN_DIR,
    Path,
    RecursiveCharacterTextSplitter,
    SentenceTransformer,
    TOP_K,
    logger,
    np,
):
    def find_top_similar_chunks(model: SentenceTransformer, markdown_dir: Path = MARKDOWN_DIR, top_k: int = TOP_K) -> None:
        paths = sorted(markdown_dir.glob("*.md"))
        if len(paths) < 2:
            raise ValueError(f"В {markdown_dir} должно быть не менее двух Markdown-файлов")
        splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP, separators=["\n## ", "\n\n", "\n", " ", ""])
        chunks, files = [], []
        for path in paths:
            merged = []
            for chunk in splitter.split_text(path.read_text(encoding="utf-8")):
                if merged and (len(chunk) < 128 or len(merged[-1]) < 128):
                    merged[-1] += "\n\n" + chunk
                else:
                    merged.append(chunk)
            if not merged or len(merged[0]) < 128:
                raise ValueError(f"Недостаточно текста в {path.name}")
            chunks.extend(merged)
            files.extend([path.name]*len(merged))
            logger.info("%s: %d чанков", path.name, len(merged))
        E = model.encode(["passage: " + chunk for chunk in chunks], normalize_embeddings=True, show_progress_bar=True)
        scores = E @ E.T
        files = np.array(files)
        i, j = np.where(np.triu(files[:, None] != files[None, :], k=1))
        top = np.argsort(scores[i, j])[::-1][:top_k]
        for rank, k in enumerate(top, start=1):
            a, b = i[k], j[k]
            print(f"\n{rank}. Score: {scores[a, b]:.4f}")
            print(f"{files[a]}:\n{chunks[a]}")
            print(f"\n{files[b]}:\n{chunks[b]}")
            print("-"*80)

    return (find_top_similar_chunks,)


@app.cell
def _(MODEL_NAME, SentenceTransformer, logger):
    logger.info("Загрузка модели эмбеддингов: %s", MODEL_NAME)
    model = SentenceTransformer(MODEL_NAME)
    return (model,)


@app.cell
def _(find_top_similar_chunks, model):
    find_top_similar_chunks(model)


if __name__ == "__main__":
    app.run()
