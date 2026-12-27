# Lesson 03 · Chunking and overlap
**Goal** — Keep a question's subject and answer together while retaining the source page. Run the examples in order with Python 3. All data is included.

## 1. Predict the split
In Lesson 02 each record held one page. Search can return a whole page, but a long page may cover several unrelated topics. A **chunk** is a passage we can retrieve independently.

Our new fictional page contains two facts. Ask **Where does the robotics club meet?** Imagine search can return only one passage. Count six words and predict where the first passage ends.

```python
page = {
    "text": "Doors open early. The robotics club meets in Room 12.",
    "metadata": {"source": "club_notes.txt", "page": 1}
}
words = page["text"].split()
print(words[:6])
print(words[6:])
```

## 2. Build a sliding window
**Size** limits how many words fit. **Overlap** repeats words from the end of one chunk at the beginning of the next. **Step = size − overlap** tells us how far to move. Here we count whitespace-separated words. Model tokens may split a word into smaller parts.

The slice excludes its ending index. We stop as soon as the last word is included, avoiding a final chunk made entirely of repeated text.

```python
def chunk_page(page, size=6, overlap=2):
    if not 0 <= overlap < size:
        raise ValueError("Require 0 <= overlap < size")
    words = page["text"].split()
    chunks = []
    for start in range(0, len(words), size - overlap):
        end = min(start + size, len(words))
        chunks.append({
            "text": " ".join(words[start:end]),
            "metadata": {**page["metadata"], "chunk": len(chunks) + 1,
                         "start_word": start, "end_exclusive": end}
        })
        if end == len(words):
            break
    return chunks

for chunk in chunk_page(page):
    print(chunk)
```

## 3. Test a hypothesis
Which is the smallest overlap that keeps the exact phrase “robotics club meets in Room 12” together with six-word chunks? Predict before running. The test checks whether a passage contains the evidence. It does not measure search ranking or model accuracy.

```python
def compare(page, size, phrase):
    for overlap in range(0, min(4, size)):
        chunks = chunk_page(page, size, overlap)
        found = any(phrase.casefold() in c["text"].casefold() for c in chunks)
        total = sum(len(c["text"].split()) for c in chunks)
        print(f"Overlap {overlap} | {len(chunks)} chunks | {total} words stored | match {found}")

compare(page, 6, "robotics club meets in Room 12")
```

**Read the results** — Overlap 2 repeats “robotics club” and preserves the complete phrase. Overlap 3 shifts the window again and loses the full phrase. More overlap can create extra work without improving the result.

## 4. Compare a different strategy
For this simple example, split at sentence boundaries. This shortcut fails on abbreviations and complex punctuation. For longer documents, try headings or paragraphs first, then split sections that exceed your limit.

```python
sentences = page["text"].split(". ")
print(sentences)
print("Words per sentence:", [len(s.split()) for s in sentences])
```

The second sentence has seven words. Keeping it intact is useful if you can allow seven words per chunk. Six was a teaching example, not a recommended production limit.

## 5. Try it on Lesson 02 records
Use your existing pages variable in the same notebook session, or run this example with the built-in page. Each page starts a fresh window. This preserves page references but can split facts across page breaks.

```python
records = globals().get("pages", [page])
all_chunks = [c for record in records for c in chunk_page(record, 6, 2)]
for item in all_chunks[:5]:
    print(item["metadata"], item["text"])
```

## Practice and journal

- Change size to 7 and overlap to 0. Does the complete answer fit in one chunk? Explain where the boundary falls.
- Try size 7 and overlap 3. Compare the result with splitting by sentence.
- Replace the sample text with a paragraph of your own. Write two questions and identify the smallest passage that supports each answer.

| Size | Overlap | Complete evidence in one chunk? | What changed? |
|---|---|---|---|
| 6 | 2 | Yes | The second chunk starts with robotics club |
| 7 | 0 | | |
| 7 | 3 | | |

**Review** — Why must overlap be smaller than size? Why copy the source and page into each chunk? What would you test before choosing a size for a real document?

**Next** — In Lesson 04 we will represent each chunk with an embedding.

