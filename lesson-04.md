# Lesson 04 · Embeddings and vectors
**Goal** — Find a passage even when the question uses different words. Run sections 1–2 offline with Python 3. Section 3 uses the internet to install a package and download a model. No PDF or paid API is required.

## 1. Predict the best result
Which fictional handbook entry answers “Can I work from home?” We keep the original text and metadata from the Lesson 03 format so a user can check the evidence.

```python
import re
chunks = [
    {"text": "Remote employees may telecommute twice weekly.", "metadata": {"source": "demo", "page": 1}},
    {"text": "Bring a laptop and charger.", "metadata": {"source": "demo", "page": 2}},
    {"text": "Lunch starts at noon.", "metadata": {"source": "demo", "page": 3}},
]
question = "Can I work from home?"
def words(text):
    return set(re.findall(r"[a-z]+", text.lower()))

for item in chunks:
    print(item["metadata"]["page"], words(question) & words(item["text"]))
```

All three sets are empty. A search based only on shared words has no reason to prefer page 1.

## 2. Build a tiny vector by hand
A vector is an ordered list of numbers. Imagine three switches in the order remote work, equipment, meals. Each switch turns on when a related word appears. This toy example uses our own rules. A trained embedding model learns patterns from examples, and its individual coordinates usually have no simple label.

```python
topics = [{"home", "telecommute", "remote"}, {"charger", "laptop"}, {"lunch", "meal"}]
def toy_vector(text):
    return [int(bool(words(text) & topic)) for topic in topics]

print("Query", toy_vector(question))
for item in chunks:
    print(item["metadata"]["page"], toy_vector(item["text"]))
print("New wording", toy_vector("Can I do my job offsite?"))
```

The first query and page 1 both produce [1, 0, 0]. The offsite query produces all zeros because we left that word out. This shows the limits of hand-written rules.

## 3. Use a trained embedding model
Run in Jupyter or Google Colab. [MiniLM model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2). The model splits text into tokens, processes each token in context and pools the results into a single vector. Check the model's input limit before choosing chunk sizes. Long inputs may be truncated.

```python
%pip install -q sentence-transformers
```

```python
from sentence_transformers import SentenceTransformer
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
texts = [item["text"] for item in chunks]
vectors = model.encode(texts, normalize_embeddings=True)
print("Input limit in tokens", model.max_seq_length)
print("Rows and dimensions", vectors.shape)
print("First five coordinates", vectors[0, :5])
assert vectors.shape == (len(chunks), 384)
```

Expect (3, 384). Row 0 belongs to chunks[0]. A longer passage still produces 384 coordinates. Keep vectors aligned with their original records. If you switch models, re-embed the chunks before comparing them to new questions, even when the dimensions match.

## 4. Retrieve a passage
Encode each new question with the same model. Normalization gives each vector length one, so a dot product computes cosine similarity. Lesson 05 will unpack the maths. A score measures similarity and cannot tell you whether the answer is correct.

```python
def search(query):
    q = model.encode(query, normalize_embeddings=True)
    scores = vectors @ q
    for i in scores.argsort()[::-1]:
        item = chunks[i]
        print(round(float(scores[i]), 3), item["metadata"], item["text"])

search(question)
```

## 5. Check the evidence
Predict the page for each question. The final question has no answer in these notes. Search will still rank the passages. Inspect the returned text before deciding whether you can answer.

```python
for prompt in ["Can I do my job offsite?", "When can I eat?", "Who approves remote work?"]:
    print(prompt)
    search(prompt)
```

## Review journal

| Question | Expected page | Actual top page | Does it answer the question? |
|---|---|---|---|
| Can I work from home? | 1 | | |
| When can I eat? | 3 | | |
| Who approves remote work? | No supporting page | | |

**Use your own data** — In a session with Lesson 03's all_chunks, replace the sample chunks with a copy of all_chunks and rerun the encoding and search cells. Use a question about your data. Keep source details with each record.

**Self-check** — What shape would eight chunks produce? Why do we retain the original text? Which step must you repeat after editing a chunk?

**Answers** — (8, 384). The text provides evidence for an answer. Re-encode the edited chunk and update its stored vector.

