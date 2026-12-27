# Lesson 02 · Load a PDF and preserve page numbers

**Goal** — Answer “Where does the lab meet?” and point to the correct page. Run the cells in order in Colab or Jupyter. The example creates a fictional handbook locally. No API key is needed.

## 1. What does a loader do?

A PDF stores a page layout. A loader extracts the text and keeps information about its origin, called **metadata**. Think of the result as a list of records. Each record has a text field and a source reference.

Install the two packages once. ReportLab creates the practice file. pypdf reads it.

```python
%pip install -q pypdf reportlab
```

## 2. Create a three-page practice PDF
Skip this step for your own PDF. The code leaves an existing file untouched.

```python
from pathlib import Path
from reportlab.pdfgen import canvas

path = Path("practice_lab.pdf")
if not path.exists():
    pdf = canvas.Canvas(str(path))
    for heading, body in [
        ("Schedule", "The RAG lab meets on Tuesday at 7 pm."),
        ("Location", "The RAG lab meets in Room 12."),
        ("Equipment", "Bring a laptop and a charger."),
    ]:
        pdf.setFont("Helvetica-Bold", 22)
        pdf.drawString(60, 740, heading)
        pdf.setFont("Helvetica", 14)
        pdf.drawString(60, 700, body)
        pdf.showPage()
    pdf.save()
```

## 3. Load one record per page

Python starts indexing at zero. Using start=1 makes our page numbers match the PDF viewer's page positions. Printed labels can differ if a document has a cover or introduction.

Keep pages separate. If you join the text too soon, it becomes harder to identify which page supports an answer.

```python
from pathlib import Path
from pypdf import PdfReader

def load_pdf(filename):
    path = Path(filename)
    reader = PdfReader(path)
    records = []
    for number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if not text:
            print(f"Check page {number}: no text extracted")
        records.append({
            "text": text,
            "metadata": {"source": path.name, "page": number}
        })
    return records

pages = load_pdf("practice_lab.pdf")
print(len(pages), "pages")
print(pages[1])
```

**Check your output** — You should see 3 pages. The second record should include Room 12 and page 2. A blank result can mean an empty page or a scan. Inspect the page before deciding whether to use optical character recognition (OCR). Keep the record so later page numbers stay correct.

## 4. Trace a fact to its source

This small keyword search tests the loader. It does not generate an answer. Predict what happens if you change the search term to “where”.

```python
def find_pages(records, term):
    return [r for r in records if term.casefold() in r["text"].casefold()]

for result in find_pages(pages, "room"):
    meta = result["metadata"]
    print(result["text"])
    print(f"Source: {meta['source']}, page {meta['page']}")
```

## 5. Practice

1. Find the page that mentions a charger. Print its source and page number.
2. Search for “lab”. Why are there two matches?
3. Try “where”. Does an empty result mean the location is missing from the PDF?
4. Upload a text-based PDF to your notebook runtime and call load_pdf with its filename. Compare two records with the original pages. Keep private documents out of public repositories.

Run the checks below on the practice file after answering.

```python
assert len(pages) == 3
assert [r["metadata"]["page"] for r in find_pages(pages, "charger")] == [3]
assert [r["metadata"]["page"] for r in find_pages(pages, "lab")] == [1, 2]
assert not find_pages(pages, "where")
assert "Room 12" in pages[1]["text"]
print("Practice checks passed.")
```

## My review notes

- In my own words, a document loader …
- The metadata I kept and why …
- A search that failed even though the fact existed …
- A question I still have …

**Next lesson** — Split long pages into chunks. Each chunk will inherit the original filename and page number.

