# Lesson 04 — Embeddings and Vectors

**Can a search engine find the right answer when the user and the document use different words?** In this lesson we will build a small search engine, inspect its rankings and check whether the best match actually answers the question.

[Why embeddings?](#why-embeddings) · [Vector basics](#vector-basics) · [Python lab](#python-lab) · [Connect your PDF](#connect-your-pdf) · [Revision](#revision) · [Notebook exercises](#notebook-exercises)

## Why embeddings?

Imagine a fictional employee handbook stored in a SQL table.

| ID | Policy |
|---|---|
| 1 | Employees can work remotely twice a week. |
| 2 | Employees receive 20 days of annual leave. |
| 3 | Salary payments are processed monthly. |

A user asks **“Can I work from home?”** You try a phrase search.

```sql
SELECT * FROM policies
WHERE content LIKE '%work from home%';
```

The query returns zero rows. Row 1 says “work remotely”. A person recognises the connection immediately. How can our program do something similar?

**Semantic search** ranks passages by how closely their meanings relate to the question. An embedding model gives us a way to calculate that relationship. Exact search still helps with identifiers like an invoice number or an error code.

## Vector basics

A **vector** is an ordered list of numbers. In Python you can represent one with a list.

```python
vector = [0.25, 0.82, 0.45]
print(len(vector))  # 3 dimensions
```

An **embedding** is a representation of an item, such as a sentence, in a space where useful relationships can be compared. In this project each text embedding is a vector.

Imagine we designed three coordinates ourselves. Each is a switch for a topic.

| Text | Remote work | Equipment | Food | Vector |
|---|---:|---:|---:|---|
| Work from home | 1 | 0 | 0 | [1, 0, 0] |
| Telecommuting | 1 | 0 | 0 | [1, 0, 0] |
| Laptop | 0 | 1 | 0 | [0, 1, 0] |
| Charger | 0 | 1 | 0 | [0, 1, 0] |
| Lunch | 0 | 0 | 1 | [0, 0, 1] |

“Work from home” and “telecommuting” now match because we gave them the same values. What happens when someone writes “Can I do my job offsite?” We would need another rule.

A trained model learns patterns from examples. It can represent degrees of similarity across many coordinates. Individual coordinates usually have no simple topic label. The following numbers are invented to illustrate the idea.

| Text | Three illustrative coordinates |
|---|---|
| Dog | [0.91, 0.82, 0.15] |
| Puppy | [0.89, 0.80, 0.17] |
| Cat | [0.78, 0.72, 0.21] |
| Car | [0.12, 0.21, 0.95] |
| Bus | [0.14, 0.23, 0.91] |

Notice how dog and puppy point in similar directions. Car and bus form another pair. In Lesson 05 we will calculate that similarity by hand.

## How a sentence becomes a vector

```mermaid
flowchart TD
    A[Input text] --> B[Tokenization]
    B --> C[Token embeddings]
    C --> D[Transformer neural network]
    D --> E[Contextual token representations]
    E --> F[Pooling]
    F --> G[Final sentence vector]
```

Consider “I deposited money in the bank” and “I sat on the river bank”. The same word appears in both. Its neighbours help identify its meaning.

1. **Tokenization** splits text into pieces. One word may contain several tokens.
2. **Token embeddings** give each token an initial numerical representation.
3. **A transformer** processes tokens in context. The representation of “bank” can change depending on whether “money” or “river” appears nearby.
4. **Pooling** combines the contextual token vectors into one sentence vector. Mean pooling averages the relevant token vectors.
5. **Optional normalization** rescales the vector to length one while preserving its direction.

## Where embeddings fit in RAG

```mermaid
flowchart TD
    A[Lesson 02 · PDF pages and metadata] --> B[Lesson 03 · Chunks]
    B --> C[Encode each chunk]
    C --> D[(Vectors, text and source IDs)]
    E[User question] --> F[Encode the question]
    F --> G[Rank passages by similarity]
    D --> G
    G --> H[Selected text and citations]
    H --> I[Generative model]
    E --> I
    I --> J[Answer to verify]
```

| Role | Embedding model | Generative language model |
|---|---|---|
| Input in our app | A chunk or a question | The question and selected passages |
| Output | A fixed-length vector | A written answer |
| Job | Help search rank passages | Explain what the evidence supports |
| Example | MiniLM | GPT, Gemini or Llama |

**A typical vector-based RAG application uses both.**

```mermaid
flowchart TD
    A[User Question] --> B[Embedding Model]
    B --> C[Question Vector]
    C --> D[(Vector Database)]
    D --> E[Relevant Text Chunks]
    E --> F[Generative LLM]
    A --> F
    F --> G[Final Answer]
```

Follow the two arrows leaving the question. One path finds relevant passages. The other carries the original question to the LLM so it knows what to answer using those passages.

The Python lab stops at retrieval. You can inspect what the writer would receive before adding a generative model.

## Python lab

Run the cells in order in Google Colab or Jupyter. All examples use fictional data. Internet access is needed for the package and first model download. No paid API key or training step is required.

### 1. Load a pretrained model

```python
%pip install -q sentence-transformers
```

```python
import numpy as np
from sentence_transformers import SentenceTransformer

model_id = "sentence-transformers/all-MiniLM-L6-v2"
model = SentenceTransformer(model_id)
print("Input limit in tokens", model.max_seq_length)
```

The [MiniLM model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) describes a model that produces 384 coordinates for each sentence or passage. The input token limit and output dimension measure different things. An oversized passage may be cut short even though its output still contains 384 numbers.

### 2. Inspect one embedding

```python
text = "I want to become an AI Engineer"
embedding = model.encode(text)
print(type(embedding))
print(embedding.shape)
print(len(embedding))
print(embedding[:5])
```

Expect a NumPy array with shape **(384,)** and length **384**. The last line prints just five coordinates so you can inspect the result.

### 3. Encode a batch

```python
sentences = [
    "I love programming",
    "I enjoy writing software",
    "I like eating pizza",
]
embeddings = model.encode(sentences)
print(embeddings.shape)  # (3, 384)
```

Think of this as a table. Each row represents one input. Each column is one coordinate. Row 0 belongs to “I love programming”. Passing a list containing one string gives a table of shape (1, 384). Passing a single string gives a vector of shape (384,).

| Chunks | Array shape | Numbers stored |
|---:|---|---:|
| 3 | (3, 384) | 1,152 |
| 1,000 | (1000, 384) | 384,000 |

### 4. Build the search index in memory

```python
documents = [
    "Employees can work remotely twice a week.",
    "Employees receive 20 days of annual leave.",
    "Salary payments are processed monthly.",
    "Employees must bring their laptops.",
]
document_embeddings = model.encode(documents, normalize_embeddings=True)
assert document_embeddings.shape == (4, 384)
```

Run this once for the current list of documents. You can reuse the matrix for many questions.

### 5. Encode a question and rank the results

```python
question = "Can I work from home?"
question_embedding = model.encode(question, normalize_embeddings=True)
scores = document_embeddings @ question_embedding

for i in np.argsort(-scores):
    print(f"{scores[i]:.3f}", documents[i])

best_index = np.argmax(scores)
print("Best match", documents[best_index])
```

The Python operator `@` computes a dot product between each document row and the question vector. Because both sides have unit length, each result is a **cosine similarity**. Four rows give four scores. The largest score identifies the closest match among these candidates.

We expect the remote-work policy to rank first. Check your actual output. A similarity score of 0.8 does **not** mean an 80% chance of being correct.

### 6. Catch a misleading match

Change the question to **“Who approves remote work?”** and rerun step 5. The remote-work policy may still win. Read it carefully. It tells us how often employees can work remotely, but it never names an approver. A grounded answer should say the policy does not specify who approves it.

## Connect your PDF

This optional exercise uses the functions from Lessons 02 and 03. Run them in the same session first. The six-word chunks used to illustrate overlap may be too short for useful search. Inspect the text before embedding it.

```python
pages = load_pdf("practice_lab.pdf")
all_chunks = [chunk for page in pages for chunk in split_document(page)]
usable = [c for c in all_chunks if c["text"].strip()]
if not usable:
    raise ValueError("Check PDF text extraction before embedding.")

vectors = model.encode([c["text"] for c in usable], normalize_embeddings=True)
records = [
    {**chunk, "model": model_id, "embedding": vector.tolist()}
    for chunk, vector in zip(usable, vectors)
]

query = model.encode("Where does the lab meet?", normalize_embeddings=True)
hit = records[int(np.argmax(vectors @ query))]
print(hit["text"])
print(hit["metadata"])
```

| Field | Why keep it? |
|---|---|
| Text | A person or a generative model can read the original evidence. |
| Metadata | Source, page and chunk number help trace the answer. |
| Embedding | Search compares this with the question vector. |
| Model ID | Helps reproduce the index and avoid mixing incompatible vectors. |

**Engineering checklist**

- Use the same model for both sides of this exercise. Two models can output 384 numbers while assigning them different meanings.
- When changing models, rebuild the document vectors. After a text edit, refresh affected chunks and remove stale entries.
- Keep the records in the same order as the matrix rows. Sorting only the text can silently attach the wrong source to a result.
- Check token limits before choosing a chunk size. A word count alone cannot guarantee that a passage fits.
- Test both answerable and unanswerable questions. A search engine can always return a winner from a nonempty list.

## Revision

**Remember the sequence** — Split the source into chunks, embed each chunk once, embed the question, rank the chunks, then read the evidence.

1. What is the difference between a vector and an embedding?
2. Why might a phrase search miss a relevant document?
3. What does 384-dimensional mean?
4. Why keep the original text and page number?
5. Why can two models with the same output shape be incompatible?
6. Which model produces vectors and which one writes the answer?
7. How could the highest-ranked passage fail to answer a question?

### Practical challenge

Predict the shape and the closest match to the first sentence before running this code.

```python
examples = [
    "I want to become an AI Engineer",
    "I am interested in machine learning development",
    "I want to buy a new car",
    "I enjoy building intelligent applications",
    "I like travelling around New Zealand",
]
matrix = model.encode(examples, normalize_embeddings=True)
print(matrix.shape)
similarities = matrix[1:] @ matrix[0]
for i in np.argsort(-similarities):
    print(round(float(similarities[i]), 3), examples[i + 1])
```

<details>
<summary>Check your prediction</summary>

Five sentences produce five vectors of 384 dimensions, giving **(5, 384)**. The slice skips the first sentence so it cannot match itself. The machine learning and intelligent applications sentences are plausible matches. Record the actual order and explain any surprises. The car sentence shares the words “I want to” with the query. Did that make it the closest match?

</details>

### My experiment log

| Question | Predicted result | Actual top result | Evidence sufficient? |
|---|---|---|---|
| Can I work from home? | Remote-work policy | | |
| Who approves remote work? | No supporting passage | | |
| Where does the lab meet? | Room 12, page 2 | | |

**Next lesson** — Calculate cosine similarity by hand and compare it with the Python result.

## Notebook exercises

These exercises follow the companion notebook. Run them in a fresh session or rerun the setup cells below.

**Goal** — Find a passage even when the question uses different words. Run sections 1–2 offline with Python 3. Section 3 uses the internet to install a package and download a model. No PDF or paid API is required.

### 1. Predict the best result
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

### 2. Build a tiny vector by hand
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

### 3. Use a trained embedding model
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

### 4. Retrieve a passage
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

### 5. Check the evidence
Predict the page for each question. The final question has no answer in these notes. Search will still rank the passages. Inspect the returned text before deciding whether you can answer.

```python
for prompt in ["Can I do my job offsite?", "When can I eat?", "Who approves remote work?"]:
    print(prompt)
    search(prompt)
```

### Review journal

| Question | Expected page | Actual top page | Does it answer the question? |
|---|---|---|---|
| Can I work from home? | 1 | | |
| When can I eat? | 3 | | |
| Who approves remote work? | No supporting page | | |

**Use your own data** — In a session with Lesson 03's all_chunks, replace the sample chunks with a copy of all_chunks and rerun the encoding and search cells. Use a question about your data. Keep source details with each record.

**Self-check** — What shape would eight chunks produce? Why do we retain the original text? Which step must you repeat after editing a chunk?

**Answers** — (8, 384). The text provides evidence for an answer. Re-encode the edited chunk and update its stored vector.

