import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import pandas as pd
    from pathlib import Path
    from collections import Counter, defaultdict
    from rapidfuzz.distance import Levenshtein

    return Counter, Levenshtein, Path, defaultdict, mo, pd


@app.cell
def _(Path):
    gt = Path("мальчики_gt.txt").read_text(encoding="utf-8-sig")
    ocr = Path("мальчики_ocr.txt").read_text(encoding="utf-8-sig")
    alpha = 1.0
    print(f"GT: {len(gt)} символов")
    print(f"OCR: {len(ocr)} символов")
    print("GT:", gt[:300])
    print("OCR:", ocr[:300])
    return alpha, gt, ocr


@app.cell
def _(Counter, Levenshtein, defaultdict):
    def train(gt, ocr):
        gt, ocr = gt.lower(), ocr.lower()
        s = "^^" + gt
        c3 = Counter(s[i:i + 3] for i in range(len(s) - 2))
        c2 = Counter(s[i:i + 2] for i in range(len(s) - 2))
        alphabet = set(gt) | set(ocr)
        c_ocr = Counter()
        for tag, i, j, k, l in Levenshtein.opcodes(gt, ocr):
            if tag in ("equal", "replace"):
                c_ocr.update(zip(gt[i:j], ocr[k:l]))
        totals = Counter()
        candidates = defaultdict(set)
        for (c, x), count in c_ocr.items():
            totals[c] += count
            candidates[x].add(c)
        return c3, c2, alphabet, c_ocr, totals, candidates

    return (train,)


@app.function
def correct(text, model, alpha):
    c3, c2, alphabet, c_ocr, totals, candidates = model
    ab = "^^"
    res = []
    for x in text.lower():
        def score(c):
            p = (c3[ab + c] + alpha)/(c2[ab] + alpha*(len(alphabet) + 1))
            q = (c_ocr[c, x] + alpha)/(totals[c] + alpha*(len(alphabet) + 1))
            return p*q
        c = max(sorted(candidates.get(x, set()) | {x}), key=score)
        res.append(c)
        ab = ab[1] + c
    return "".join(c.upper() if x.isupper() else c for c, x in zip(res, text))


@app.cell
def _(alpha, gt, ocr, train):
    model = train(gt, ocr)
    corrected = correct(ocr, model, alpha)
    return (corrected,)


@app.cell
def _(corrected, gt, ocr):
    print("OCR:", ocr[:400])
    print("Коррекция:", corrected[:400])
    print("GT:", gt[:400])


@app.cell
def _(Levenshtein, corrected, gt, ocr, pd):
    before = Levenshtein.distance(gt, ocr)
    after = Levenshtein.distance(gt, corrected)
    reduction = 100*(before - after)/before if before else 0.0
    results = pd.DataFrame([{"before": before, "after": after, "reduction_%": reduction}])
    results.round(2)
    return (results,)


@app.cell
def _(Path, corrected, mo, results):
    Path("мальчики_corrected.txt").write_text(corrected, encoding="utf-8")
    _row = results.iloc[-1]
    mo.md(f"""
    **До коррекции:** {int(_row['before'])}
    **После коррекции:** {int(_row['after'])}
    **Снижение расстояния Левенштейна:** {_row['reduction_%']:.2f}%.
    """)


if __name__ == "__main__":
    app.run()
