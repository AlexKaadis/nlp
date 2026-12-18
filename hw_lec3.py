import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import gensim.downloader as api
    import ahocorasick
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from collections import Counter
    from itertools import chain, islice
    from time import perf_counter

    return (
        Counter,
        ahocorasick,
        api,
        chain,
        islice,
        mo,
        np,
        pd,
        perf_counter,
        plt,
    )


@app.cell
def _():
    n_words = 10000
    n_texts = 1000
    text_len = 20
    n_tokens = 1000000
    seed = 42
    return n_texts, n_tokens, n_words, seed, text_len


@app.cell
def _(
    Counter,
    api,
    chain,
    islice,
    n_texts,
    n_tokens,
    n_words,
    np,
    seed,
    text_len,
):
    corpus = api.load("text8")
    tokens = list(islice(chain.from_iterable(corpus), n_tokens))
    words = [w for w, _ in Counter(tokens).most_common(n_words)]
    rng = np.random.default_rng(seed)
    starts = rng.choice(len(tokens)//text_len, n_texts, replace=False)*text_len
    texts = [" ".join(tokens[i:i + text_len]) for i in starts]
    assert len(words) == n_words and len(texts) == n_texts
    print(f"Словарь: {len(words)} слов")
    print(f"Тексты: {len(texts)}, по {text_len} слов")
    print(f"Средняя длина текста: {np.mean([len(t) for t in texts]):.1f} символов")
    print("Пример словаря:", words[:15])
    print("Пример текста:", texts[0])
    return texts, words


@app.function
def naive_search(text, pattern):
    n = len(text)
    m = len(pattern)
    matches = []
    for i in range(n - m + 1):
        found = True
        for j in range(m):
            if text[i + j] != pattern[j]:
                found = False
                break
        if found:
            matches.append(i)
    return matches


@app.cell
def _():
    def z_function(s):
        n = len(s)
        z = [0]*n
        l = 0
        r = 0
        for i in range(1, n):
            if i < r:
                z[i] = min(r - i, z[i - l])
            while i + z[i] < n and s[z[i]] == s[i + z[i]]:
                z[i] += 1
            if i + z[i] > r:
                l = i
                r = i + z[i]
        return z

    def z_search(text, pattern):
        m = len(pattern)
        s = pattern + text
        z = z_function(s)
        matches = []
        for i in range(m, len(s)):
            if z[i] >= m:
                matches.append(i - m)
        return matches

    return (z_search,)


@app.cell
def _():
    def prefix_function(pattern):
        m = len(pattern)
        p = [0]*m
        k = 0
        for i in range(1, m):
            while k > 0 and pattern[i] != pattern[k]:
                k = p[k - 1]
            if pattern[i] == pattern[k]:
                k += 1
            p[i] = k
        return p

    def prefix_search(text, pattern):
        m = len(pattern)
        s = pattern + "#" + text
        p = prefix_function(s)
        matches = []
        for i in range(m + 1, len(s)):
            if p[i] == m:
                matches.append(i - 2*m)
        return matches

    return prefix_function, prefix_search


@app.function
def kmp(text, pattern, p):
    n = len(text)
    m = len(pattern)
    k = 0
    matches = []
    for i in range(n):
        while k > 0 and text[i] != pattern[k]:
            k = p[k - 1]
        if text[i] == pattern[k]:
            k += 1
        if k == m:
            matches.append(i - m + 1)
            k = p[k - 1]
    return matches


@app.cell
def _():
    b = 257
    MOD = 1000000007

    def char_code(c):
        return ord(c) + 1

    def compute_hash(s, start, end):
        h = 0
        for i in range(start, end + 1):
            h = (h*b + char_code(s[i])) % MOD
        return h

    def rabin_karp_search(text, pattern_hash, m, pattern):
        n = len(text)
        matches = []
        if m > n:
            return matches
        window_hash = compute_hash(text, 0, m - 1)
        power = pow(b, m - 1, MOD)
        if window_hash == pattern_hash and text[:m] == pattern:
            matches.append(0)
        for i in range(m, n):
            window_hash = (window_hash - char_code(text[i - m])*power) % MOD
            window_hash = (window_hash*b + char_code(text[i])) % MOD
            if window_hash == pattern_hash and text[i - m + 1:i + 1] == pattern:
                matches.append(i - m + 1)
        return matches

    return MOD, b, char_code, compute_hash, rabin_karp_search


@app.cell
def _(MOD, b, char_code, compute_hash):
    def rabin_karp_add_word(word, index, dictionary):
        m = len(word)
        h = compute_hash(word, 0, m - 1)
        if m not in dictionary:
            dictionary[m] = {}
        if h not in dictionary[m]:
            dictionary[m][h] = []
        dictionary[m][h].append(index)

    def rabin_karp_multi_search(text, dictionary, words):
        n = len(text)
        matches = []
        for m in dictionary.keys():
            if m > n:
                continue
            window_hash = compute_hash(text, 0, m - 1)
            power = pow(b, m - 1, MOD)
            if window_hash in dictionary[m]:
                for index in dictionary[m][window_hash]:
                    if text[:m] == words[index]:
                        matches.append((index, 0))
            for i in range(m, n):
                window_hash = (window_hash - char_code(text[i - m])*power) % MOD
                window_hash = (window_hash*b + char_code(text[i])) % MOD
                if window_hash in dictionary[m]:
                    for index in dictionary[m][window_hash]:
                        if text[i - m + 1:i + 1] == words[index]:
                            matches.append((index, i - m + 1))
        return matches

    def build_dictionary(words):
        dictionary = {}
        for index, word in enumerate(words):
            rabin_karp_add_word(word, index, dictionary)
        return dictionary

    return build_dictionary, rabin_karp_multi_search


@app.cell
def _(ahocorasick):
    def build_automaton(words):
        automaton = ahocorasick.Automaton()
        for index, word in enumerate(words):
            automaton.add_word(word, (index, len(word)))
        automaton.make_automaton()
        return automaton

    def aho_search(text, automaton):
        matches = []
        for end, (index, m) in automaton.iter(text):
            matches.append((index, end - m + 1))
        return matches

    return aho_search, build_automaton


@app.cell
def _(
    aho_search,
    build_automaton,
    build_dictionary,
    compute_hash,
    prefix_function,
    prefix_search,
    rabin_karp_multi_search,
    rabin_karp_search,
    z_search,
):
    single = {
        "Naive": (None, naive_search),
        "Z-function": (None, z_search),
        "Prefix-function": (None, prefix_search),
        "KMP": (prefix_function, kmp),
        "Rabin-Karp": (lambda pattern: compute_hash(pattern, 0, len(pattern) - 1),
                       lambda text, pattern, h: rabin_karp_search(text, h, len(pattern), pattern))
    }
    multi = {
        "Rabin-Karp multi": (build_dictionary, lambda text, data, words: rabin_karp_multi_search(text, data, words)),
        "Aho-Corasick (library)": (build_automaton, lambda text, data, words: aho_search(text, data))
    }
    return multi, single


@app.cell
def _(multi, single):
    def check(words, texts):
        for text in texts:
            expected = [(j, i) for j, word in enumerate(words) for i in range(len(text) - len(word) + 1) if text[i:i + len(word)] == word]
            for name, (prepare, search) in single.items():
                matches = []
                for j, word in enumerate(words):
                    pos = search(text, word) if prepare is None else search(text, word, prepare(word))
                    matches.extend((j, i) for i in pos)
                assert sorted(matches) == sorted(expected), name
            for name, (prepare, search) in multi.items():
                assert sorted(search(text, prepare(words), words)) == sorted(expected), name

    return (check,)


@app.cell
def _(check, texts, words):
    check(["a", "aa", "aaa", "ab", "b", "aba", "ba", "xyz", "longpattern"], ["", "aaaaa", "ababa", "xyz a", "no match"])
    check(words[:100], texts[:5])
    print("Все алгоритмы прошли проверку позиций, включая перекрывающиеся вхождения.")
    ready = True
    return (ready,)


@app.cell
def _(multi, perf_counter, single):
    def benchmark(name, words, texts):
        if name in single:
            prepare, search = single[name]
            start = perf_counter()
            data = [prepare(word) for word in words] if prepare is not None else None
            prep = perf_counter() - start if data is not None else 0.0
            start = perf_counter()
            counts = []
            for text in texts:
                count = 0
                for j, word in enumerate(words):
                    if data is None:
                        count += len(search(text, word))
                    else:
                        count += len(search(text, word, data[j]))
                counts.append(count)
        else:
            prepare, search = multi[name]
            start = perf_counter()
            data = prepare(words)
            prep = perf_counter() - start
            start = perf_counter()
            counts = [len(search(text, data, words)) for text in texts]
        elapsed = perf_counter() - start
        return prep, elapsed, counts

    return (benchmark,)


@app.cell
def _(benchmark, mo, multi, pd, ready, single, texts, words):
    mo.stop(not ready)
    rows = []
    ref = None
    for _name in [*single, *multi]:
        _prep, _elapsed, _counts = benchmark(_name, words, texts)
        if ref is None:
            ref = _counts
        assert _counts == ref, f"Различие результатов: {_name}"
        print(f"{_name}: {_elapsed:.3f} с, {sum(_counts)} вхождений", flush=True)
        rows.append({"algorithm": _name, "prep_s": _prep, "search_s": _elapsed, "total_s": _prep + _elapsed, "matches": sum(_counts)})
    results = pd.DataFrame(rows)
    results["speedup"] = results.loc[0, "search_s"]/results["search_s"]
    results.to_csv("lec3_results.csv", index=False)
    results.round(4)
    return (results,)


@app.cell
def _(plt, results):
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.barh(results["algorithm"], results["total_s"], label="Total")
    ax.barh(results["algorithm"], results["search_s"], label="Search")
    ax.set_xscale("log")
    ax.set_xlabel("Time, s (log scale)")
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig


@app.cell
def _(mo, results):
    best = results.loc[results["search_s"].idxmin()]
    total_best = results.loc[results["total_s"].idxmin()]
    mo.md(f"""
    **Результаты:** все алгоритмы нашли по {int(best['matches']):,} вхождений.
    Самый быстрый поиск: **{best['algorithm']}** ({best['search_s']:.4f} с), ускорение относительно наивного алгоритма — {best['speedup']:.2f} раза.
    """)


if __name__ == "__main__":
    app.run()
