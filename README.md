# RAG Tutor

My learning journal and Python practice project for **Retrieval-Augmented Generation (RAG)**. My goal is to build a personal assistant that answers questions from my study notes and PDFs, cites its sources and flags missing information.

[Lesson 01](#lesson-01-how-rag-works) · [Python exercise](#python-exercise) · [Roadmap](#roadmap) · [Study journal](#study-journal)

## Lesson 01. How RAG works

Think of an open-book exam. A search system chooses the pages, then a language model reads them and writes an answer. If the right page is missing, the model may still sound confident.

| Step | What happens | Example |
| --- | --- | --- |
| Retrieve | Search for passages related to the question | “When is our lab?” finds note N4 |
| Augment | Add the passages and their IDs to the question | “[N4] Our RAG lab meets on Tuesday at 7 pm.” |
| Generate | Ask the language model to answer using the evidence | “Tuesday at 7 pm [N4].” |

### Preparing the notes

In a vector-based system, indexing happens when the source material changes. Updating a fact means refreshing the relevant index entries. The language model can stay the same.

```mermaid
flowchart TD
    A[Notes and PDFs] --> B[Extract text and source IDs]
    B --> C[Split into chunks]
    C --> D[Create embeddings]
    D --> E[(Store vectors, text and IDs)]
```

### Answering a question

```mermaid
flowchart TD
    A[Question] --> B[Embed the question]
    B --> C[Search the index]
    D[(Indexed notes)] --> C
    C --> E[Select relevant passages]
    E --> F[Build prompt]
    A --> F
    F --> G[Generate answer]
    G --> H[Check claims against sources]
```

### Terms to remember

| Term | Meaning |
| --- | --- |
| Chunk | A passage small enough to retrieve on its own. Keep related facts together. |
| Overlap | Text repeated across adjacent chunks to preserve context near a boundary. |
| Embedding | A numerical representation of text that can capture similarities in meaning. |
| Vector database | Stores vectors and finds nearby ones, usually with linked text and metadata. |
| Semantic search | Matches related meanings, such as “work from home” and “remote work”. |
| Top-k | The maximum number of results requested from search. |
| Grounding | Supporting the answer with evidence from the retrieved material. |

## Python exercise

Run this example in Python 3 or a notebook cell. It uses word matching so you can inspect retrieval before introducing embeddings. No packages or API key are required.

```python
import re

notes = {
    "N1": "Chunking splits documents into smaller passages.",
    "N4": "Our RAG lab meets on Tuesday at 7 pm.",
}

def words(text):
    return set(re.findall(r"[a-z0-9]+", text.lower())) - {
        "when", "where", "does", "our", "the", "is", "what"
    }

def build_prompt(question, k=2):
    scores = [(len(words(question) & words(text)), key)
              for key, text in notes.items()]
    hits = [key for score, key in sorted(scores, reverse=True) if score][:k]
    if not hits:
        return None
    evidence = "\n".join(f"[{key}] {notes[key]}" for key in hits)
    return (
        "Use only the notes. Cite each source ID. "
        "If a fact is missing, say so.\n"
        f"Notes below\n{evidence}\nQuestion: {question}"
    )

print(build_prompt("When does our RAG lab meet?") or "No matching notes.")
```

Paste the printed prompt into a language model to complete the generation step. Check the answer against N4. Then change the question and run again.

| Test question | Expected result | What it checks |
| --- | --- | --- |
| When does our RAG lab meet? | Tuesday at 7 pm [N4] | Correct retrieval and answer |
| Where does our RAG lab meet? | The location is unknown | A relevant note can lack the requested fact |
| Which evening is the workshop scheduled? | No matching notes | Different wording can defeat keyword search |

**Try it yourself.** Add a note with a room number. Ask the location question again. Compare the retrieved notes with `k=1` and `k=2`. Which facts disappear?

## Roadmap

- [x] 01 — Understand the two RAG pipelines
- [ ] 02 — Load documents and retain page numbers
- [ ] 03 — Compare chunk sizes and overlap
- [ ] 04 — Create embeddings with Hugging Face models
- [ ] 05 — Calculate cosine similarity
- [ ] 06 — Store and query vectors in Chroma
- [ ] 07 — Compare semantic search with keyword search
- [ ] 08 — Build prompts with citations
- [ ] 09 — Build an end-to-end Python assistant
- [ ] 10 — Implement the same workflow with LangChain
- [ ] 11 — Experiment with hybrid search and reranking
- [ ] 12 — Evaluate retrieval and answer accuracy separately
- [ ] 13 — Support follow-up questions
- [ ] 14 — Explore when an agent should retrieve more evidence
- [ ] 15 — Build a FastAPI backend and React interface

## Study journal

Copy this section for each new reading or experiment.

### YYYY-MM-DD — Topic

- **Source** —
- **In my own words** —
- **Example or code I tried** —
- **Expected result** —
- **Actual result** —
- **What I still need to understand** —
- **Next experiment** —

### Review questions

1. What changes in the index when a document is edited?
2. How do an embedding model and a generative model contribute to the answer?
3. Why might the closest search result fail to answer a question?
4. How would I tell whether a mistake came from retrieval or generation?

## Reading

[Ashutosh Krishna, *RAG Explained Simply with a Real Project*](https://www.freecodecamp.org/news/rag-explained-simply-with-a-real-project/) — freeCodeCamp, May 28, 2026. The tutorial builds a PDF chatbot with Python, LangChain, Gemini and ChromaDB.
