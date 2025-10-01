### Project: Medical Q&A with Semantic Search (Neuromodulation and Functional Integrative Medicine)

This project builds a domain-focused chatbot for medical Q&A, grounded in neuromodulation and functional integrative medicine. It augments a base LLM with a curated subset of the Medical Transcriptions dataset to improve factuality and reduce hallucinations.

### Dataset
- **Source**: Medical Transcriptions (Kaggle; scraped from mtsamples.com)
- **Scope**: Filtered to specialties relevant to neuromodulation and functional/integrative medicine
- **Files** (`data/`):
  - `mtsamples.csv` (raw samples)
  - `data_embeddings.csv`, `data_distances.csv`, `data_questions_distances.csv` (precomputed artifacts)

### Approach
- **Retrieval**: Semantic search using embeddings; ranks context by cosine distance via `helper.py:get_rows_sorted_by_relevance`
- **Embeddings model**: `text-embedding-ada-002`
- **Generation**: Prompts composed with top-ranked context; answers produced via the Completions API
- **Result**: More accurate, grounded responses than base model prompts without context

### Repository Structure
- `project.ipynb`: End-to-end workflow (filtering, embeddings, retrieval, prompting, evaluation)
- `config/constants.py`: Domain term lists, specialties, `EMBEDDING_MODEL_NAME`
- `helper.py`: Utility for relevance ranking
- `data/`: Dataset and derived artifacts

### Quickstart
```bash
# Python 3.10+ recommended
pip install openai pandas jupyter

# launch notebook
jupyter notebook project.ipynb
```
In the notebook:
- Configure API credentials and base URL (see below)
- Compute/load embeddings
- Retrieve top-k context and generate answers

### OpenAI API Version and Usage
- **API**: OpenAI Python SDK against the v1 REST API via a hosted base URL `https://openai.vocareum.com/v1`.
- **Embeddings**: Legacy `text-embedding-ada-002` via `openai.embeddings_utils.get_embedding`.
- **Completions**: Legacy Completions API (`openai.Completion.create`) rather than the newer Chat Completions.
- **Migration note**: For newer setups, prefer `text-embedding-3-small`/`-large` and Chat Completions (`client.chat.completions.create`), updating code and token limits accordingly.

### Configuration
```python
import os, openai
openai.api_base = os.getenv("OPENAI_API_BASE", "https://openai.vocareum.com/v1")
openai.api_key = os.getenv("OPENAI_API_KEY")
# Update model names in `config/constants.py` if you upgrade models.
```

### Ethics and Limitations
- This is for educational/demo purposes only. It is not medical advice.
- Clinical content should be reviewed by qualified professionals before real-world use.

### License
See `LICENSE.txt`.