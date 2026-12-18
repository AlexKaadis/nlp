import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _():
    from pathlib import Path
    import json
    import re
    import time

    import pandas as pd
    import requests
    from bs4 import BeautifulSoup
    from deep_translator import GoogleTranslator
    from nltk.stem.snowball import SnowballStemmer
    from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
    from nltk.translate.meteor_score import meteor_score
    from pypdf import PdfReader
    from razdel import sentenize, tokenize

    return (
        BeautifulSoup,
        GoogleTranslator,
        Path,
        PdfReader,
        SmoothingFunction,
        SnowballStemmer,
        json,
        meteor_score,
        pd,
        re,
        requests,
        sentence_bleu,
        sentenize,
        time,
        tokenize,
    )


@app.cell
def _(BeautifulSoup, requests):
    literature_url = (
        "https://ru.wikisource.org/wiki/"
        "%D0%91%D1%80%D0%B0%D1%82%D1%8C%D1%8F_%D0%9A%D0%B0%D1%80%D0%B0%D0%B7%D0%BE%D0%B2%D1%8B_"
        "%28%D0%94%D0%BE%D1%81%D1%82%D0%BE%D0%B5%D0%B2%D1%81%D0%BA%D0%B8%D0%B9%29/"
        "%D0%9A%D0%BD%D0%B8%D0%B3%D0%B0_%D0%BF%D0%B5%D1%80%D0%B2%D0%B0%D1%8F/I"
    )
    _api_url = "https://ru.wikisource.org/w/api.php"
    _page_title = "Братья Карамазовы (Достоевский)/Книга первая/I"

    _response = requests.get(
        _api_url,
        params={
            "action": "parse",
            "page": _page_title,
            "prop": "text",
            "format": "json",
            "formatversion": 2,
        },
        headers={"User-Agent": "MIPT-NLP-homework/1.0 (educational use)"},
        timeout=30,
    )
    _response.raise_for_status()
    _data = _response.json()
    if "error" in _data:
        raise RuntimeError(_data["error"])
    _soup = BeautifulSoup(_data["parse"]["text"], "html.parser")
    _paragraphs = []
    for _p in _soup.find_all("p"):
        _paragraph_text = _p.get_text(" ", strip=True)
        if _paragraph_text:
            _paragraphs.append(_paragraph_text)
    literature_text = "\n".join(_paragraphs)
    if not literature_text:
        raise RuntimeError("Не удалось извлечь текст главы из Wikisource.")
    return (literature_text,)


@app.cell
def _(literature_text):
    print("Корпус 1: Братья Карамазовы")
    print("Количество символов:", len(literature_text))
    print()
    print(literature_text[:1200])


@app.cell
def _(Path):
    article_path = Path(
        "2026_Al_KazirNB_AbgaryanAA_YarykinaMS_et_al_Adaptatsiya_neyrosetevykh.pdf"
    )
    return (article_path,)


@app.cell
def _(PdfReader, article_path, re):
    if not article_path.exists():
        raise FileNotFoundError(
            f"Не найден файл статьи: {article_path}\n"
            "Положи PDF статьи рядом с hw_lec2_google_full.py."
        )
    _reader = PdfReader(article_path)
    article_pages = []
    for _page in _reader.pages:
        _page_text = _page.extract_text() or ""
        article_pages.append(_page_text)
    _article_raw = "\n".join(article_pages)
    scientific_text = re.sub(r"-\s*\n\s*", "", _article_raw)
    scientific_text = re.sub(r"\s*\n\s*", " ", scientific_text)
    scientific_text = re.sub(r"[ \t]+", " ", scientific_text).strip()
    _start_match = re.search(r"Аннотация", scientific_text, flags=re.IGNORECASE)
    _end_match = re.search(
        r"СПИСОК ЛИТЕРАТУРЫ",
        scientific_text,
        flags=re.IGNORECASE,
    )

    if _start_match:
        scientific_text = scientific_text[_start_match.start():]
    if _end_match:
        scientific_text = scientific_text[:_end_match.start()]

    scientific_text = scientific_text.strip()
    return article_pages, scientific_text


@app.cell
def _(article_pages, scientific_text):
    print("Корпус 2: научная статья")
    print("Количество страниц PDF:", len(article_pages))
    print("Количество символов:", len(scientific_text))
    print()
    print(scientific_text[:1200])


@app.cell
def _(literature_text, scientific_text):
    corpora = {
        "literature": literature_text,
        "science": scientific_text,
    }

    print("Корпуса готовы:")
    for _name, _text in corpora.items():
        print(f"{_name}: {len(_text):,} символов")
    return (corpora,)


@app.cell
def _(corpora, sentenize):
    sentences = {}
    for _corpus_name, _text in corpora.items():
        _corpus_sentences = [
            _sentence.text.strip()
            for _sentence in sentenize(_text)
            if _sentence.text.strip()
        ]
        sentences[_corpus_name] = _corpus_sentences
    literature_sentences = sentences["literature"]
    science_sentences = sentences["science"]

    print("Количество предложений:")
    print(f"Литература: {len(literature_sentences)}")
    print(f"Научная статья: {len(science_sentences)}")
    return literature_sentences, science_sentences


@app.cell
def _(literature_sentences, science_sentences):
    print("Первые 5 предложений литературного корпуса:\n")
    for _i, _sentence in enumerate(literature_sentences[:5], start=1):
        print(f"{_i}. {_sentence}")

    print("\nПервые 5 предложений научного корпуса:\n")
    for _i, _sentence in enumerate(science_sentences[:5], start=1):
        print(f"{_i}. {_sentence}")


@app.cell
def _(literature_sentences, science_sentences):
    MAX_SENTENCES = None
    selected_sentences = []
    _corpora_sentences = {
        "literature": literature_sentences,
        "science": science_sentences,
    }
    for _corpus_name, _corpus_sentences in _corpora_sentences.items():
        _current_sentences = (
            _corpus_sentences
            if MAX_SENTENCES is None
            else _corpus_sentences[:MAX_SENTENCES]
        )
        for _sentence_id, _sentence in enumerate(_current_sentences, start=1):
            selected_sentences.append(
                {
                    "uid": f"{_corpus_name}_{_sentence_id:04d}",
                    "corpus": _corpus_name,
                    "sentence_id": _sentence_id,
                    "original_ru": _sentence,
                }
            )
    print(f"Всего предложений для перевода: {len(selected_sentences)}")
    return (selected_sentences,)


@app.cell
def _(mo):
    run_google = mo.ui.run_button(label="Запустить Google Translate")
    run_google
    return (run_google,)


@app.cell
def _(GoogleTranslator, Path, json, run_google, selected_sentences, time):
    google_cache_path = Path("google_roundtrip.json")
    if google_cache_path.exists():
        google_results = json.loads(
            google_cache_path.read_text(encoding="utf-8")
        )
    else:
        google_results = []
    _google_by_uid = {
        _item["uid"]: _item
        for _item in google_results
        if "uid" in _item
    }
    if run_google.value:
        _ru_to_en = GoogleTranslator(source="ru", target="en")
        _en_to_ru = GoogleTranslator(source="en", target="ru")
        for _index, _item in enumerate(selected_sentences, start=1):
            _uid = _item["uid"]
            if _uid in _google_by_uid:
                continue
            _last_error = None
            for _attempt in range(3):
                try:
                    _english = _ru_to_en.translate(_item["original_ru"])
                    _back_ru = _en_to_ru.translate(_english)
                    _result = {
                        **_item,
                        "google_en": _english,
                        "google_back_ru": _back_ru,
                    }
                    _google_by_uid[_uid] = _result
                    google_cache_path.write_text(
                        json.dumps(
                            list(_google_by_uid.values()),
                            ensure_ascii=False,
                            indent=2,
                        ),
                        encoding="utf-8",
                    )
                    print(
                        f"[{_index}/{len(selected_sentences)}] "
                        f"{_uid} готов"
                    )
                    time.sleep(0.25)
                    break
                except Exception as _error:
                    _last_error = _error
                    time.sleep(2)
            else:
                raise RuntimeError(
                    f"Не удалось перевести {_uid}: {_last_error}"
                )
        google_results = list(_google_by_uid.values())
    print(
        f"Google Translate: готово "
        f"{len(google_results)}/{len(selected_sentences)} предложений"
    )
    if google_results:
        print()
        print("Пример:")
        print("RU:     ", google_results[0]["original_ru"])
        print("EN:     ", google_results[0]["google_en"])
        print("RU back:", google_results[0]["google_back_ru"])
    return (google_results,)


@app.cell
def _(tokenize):
    def tokenize_ru(text):
        return [
            _token.text.lower()
            for _token in tokenize(text)
            if _token.text.strip()
        ]

    return (tokenize_ru,)


@app.cell
def _(SnowballStemmer):
    russian_stemmer = SnowballStemmer("russian")
    class NoWordNet:
        def synsets(self, _word):
            return []
    no_wordnet = NoWordNet()
    return no_wordnet, russian_stemmer


@app.cell
def _(
    SmoothingFunction,
    google_results,
    meteor_score,
    no_wordnet,
    russian_stemmer,
    sentence_bleu,
    tokenize_ru,
):
    _smoother = SmoothingFunction().method1
    metric_rows = []
    for _item in google_results:
        _reference = tokenize_ru(_item["original_ru"])
        _hypothesis = tokenize_ru(_item["google_back_ru"])

        if not _reference or not _hypothesis:
            continue
        _bleu = sentence_bleu(
            [_reference],
            _hypothesis,
            weights=(0.25, 0.25, 0.25, 0.25),
            smoothing_function=_smoother,
        )
        _meteor = meteor_score(
            [_reference],
            _hypothesis,
            stemmer=russian_stemmer,
            wordnet=no_wordnet,
        )
        metric_rows.append(
            {
                **_item,
                "bleu": _bleu,
                "meteor": _meteor,
            }
        )
    print(f"Метрики посчитаны для {len(metric_rows)} предложений.")
    return (metric_rows,)


@app.cell
def _(metric_rows, pd):
    results_df = pd.DataFrame(metric_rows)
    if not results_df.empty:
        results_df = results_df[
            [
                "uid",
                "corpus",
                "sentence_id",
                "original_ru",
                "google_en",
                "google_back_ru",
                "bleu",
                "meteor",
            ]
        ]

    results_df
    return (results_df,)


@app.cell
def _(results_df):
    if not results_df.empty:
        print("Примеры оценок:\n")
        for _, _row in results_df.head(5).iterrows():
            print(_row["uid"])
            print("Исходное:", _row["original_ru"])
            print("Обратно:", _row["google_back_ru"])
            print(
                f"BLEU={_row['bleu']:.4f}, "
                f"METEOR={_row['meteor']:.4f}"
            )
            print()


@app.cell
def _(pd, results_df):
    if results_df.empty:
        summary_df = pd.DataFrame(
            columns=["corpus", "translator", "sentences", "BLEU", "METEOR"]
        )
    else:
        summary_df = (
            results_df.groupby("corpus", as_index=False)
            .agg(
                sentences=("uid", "count"),
                BLEU=("bleu", "mean"),
                METEOR=("meteor", "mean"),
            )
        )
        summary_df.insert(1, "translator", "Google Translate")

        _overall = pd.DataFrame(
            [
                {
                    "corpus": "all",
                    "translator": "Google Translate",
                    "sentences": len(results_df),
                    "BLEU": results_df["bleu"].mean(),
                    "METEOR": results_df["meteor"].mean(),
                }
            ]
        )
        summary_df = pd.concat(
            [summary_df, _overall],
            ignore_index=True,
        )
    summary_df
    return (summary_df,)


@app.cell
def _(summary_df):
    if not summary_df.empty:
        print("Сводная таблица:")
        print(summary_df.to_string(index=False))


@app.cell
def _(summary_df):
    if not summary_df.empty:
        _corpus_rows = summary_df[summary_df["corpus"] != "all"]
        if len(_corpus_rows) >= 2:
            _best_bleu = _corpus_rows.loc[_corpus_rows["BLEU"].idxmax()]
            _best_meteor = _corpus_rows.loc[_corpus_rows["METEOR"].idxmax()]
            print("Вывод:")
            print(
                "По BLEU лучше сохраняется корпус "
                f"'{_best_bleu['corpus']}' "
                f"({float(_best_bleu['BLEU']):.4f})."
            )
            print(
                "По METEOR лучше сохраняется корпус "
                f"'{_best_meteor['corpus']}' "
                f"({float(_best_meteor['METEOR']):.4f})."
            )
            print(
                "После добавления результатов LLM в эту же таблицу "
                "можно будет напрямую сравнить два переводчика."
            )


@app.cell
def _(Path, results_df, summary_df):
    detailed_results_path = Path("google_translation_metrics.csv")
    summary_path = Path("google_summary.csv")
    if not results_df.empty:
        results_df.to_csv(detailed_results_path, index=False, encoding="utf-8-sig")
        summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig")
        print(f"Подробные результаты: {detailed_results_path.resolve()}")
        print(f"Сводная таблица: {summary_path.resolve()}")


if __name__ == "__main__":
    app.run()
