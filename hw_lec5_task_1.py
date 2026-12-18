import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import logging
    import re
    from pathlib import Path
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    return (
        DocumentConverter,
        InputFormat,
        Path,
        PdfFormatOption,
        PdfPipelineOptions,
        logging,
        mo,
        re,
    )


@app.cell
def _(Path):
    data_dir = Path("data")
    markdown_dir = data_dir/"markdown"
    pdf_paths = (data_dir/"Толстой_ЛН.pdf", data_dir/"Толстой_АН.pdf")
    return markdown_dir, pdf_paths


@app.cell
def _(re):
    def clean_text(text):
        text = re.sub(r"(?<!!)\[([^\]\n]+)\]\((?:[^()\n]|\([^()\n]*\))*\)", r"\1", text)
        text = re.sub(r"(?i)[ \t]*\(http\s*s?\s*://(?:[^()]|\([^()]*\))*\)", "", text)
        pattern = r"(?m)^## ([^\n]+)\n(?:[ \t]*\n)*## ([^\n]+)"
        while re.search(pattern, text):
            text = re.sub(pattern, lambda m: "## " + m[1].strip() + ": " + m[2].strip(), text)
        return text

    return (clean_text,)


@app.cell
def _(
    DocumentConverter,
    InputFormat,
    PdfFormatOption,
    PdfPipelineOptions,
    clean_text,
):
    def convert_pdf_to_markdown(pdf_path, output_path):
        options = PdfPipelineOptions()
        options.do_ocr = False
        options.do_table_structure = False
        converter = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)})
        text = converter.convert(pdf_path).document.export_to_markdown()
        output_path.write_text(clean_text(text), encoding="utf-8")

    return (convert_pdf_to_markdown,)


@app.cell
def _(convert_pdf_to_markdown, logging, markdown_dir, pdf_paths):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
    markdown_dir.mkdir(parents=True, exist_ok=True)
    md_paths = []
    for _pdf_path in pdf_paths:
        _output_path = markdown_dir/f"{_pdf_path.stem}.md"
        logging.info("Обработка %s → %s", _pdf_path.name, _output_path)
        convert_pdf_to_markdown(_pdf_path, _output_path)
        md_paths.append(_output_path)
    return (md_paths,)


@app.cell
def _(md_paths, mo):
    for _path in md_paths:
        _text = _path.read_text(encoding="utf-8")
        assert _text.strip(), f"Пустой Markdown: {_path}"
        print(f"{_path.name}: {len(_text)} символов")
    mo.vstack([mo.vstack([mo.md(f"### {_path.name}"), mo.md(_path.read_text(encoding="utf-8")[:1500])]) for _path in md_paths])


if __name__ == "__main__":
    app.run()
