# YouTube Video Q&A with RAG (LangChain + FAISS + OpenAI)

A lightweight Retrieval-Augmented Generation (RAG) notebook that fetches a YouTube video's English transcript, indexes it in FAISS, and answers grounded questions strictly from the video content using LangChain Expression Language (LCEL).

## Pipeline Overview

1. **Ingestion** — Fetches English captions via `youtube-transcript-api` (`YouTubeTranscriptApi().fetch(...)`) and joins snippets into text. *(Demo video ID: `IHZwWFHWa-w`, on neural networks & gradient descent.)*
2. **Chunking** — Splits the transcript with `RecursiveCharacterTextSplitter` (`chunk_size=1000`, `chunk_overlap=200`).
3. **Embedding & Vector Store** — Embeds chunks with `OpenAIEmbeddings` (`text-embedding-3-small`) and stores them in an in-memory `FAISS` index.
4. **Retrieval** — Wraps FAISS as a similarity retriever returning the top `k=4` chunks per query.
5. **Augmentation & Generation** — Combines retrieved context and the user question in a grounded `PromptTemplate` (instructed to say it doesn't know if context is insufficient) and runs `ChatOpenAI` (`gpt-4o-mini`, `temperature=0.2`).
6. **LCEL Chain** — Connects everything as `RunnableParallel | prompt | llm | StrOutputParser`.

## Setup

### 1. Install dependencies
```bash
pip install youtube-transcript-api langchain langchain-community langchain-openai langchain-text-splitters faiss-cpu tiktoken python-dotenv
```

### 2. Configure your OpenAI API key
* **Local (Jupyter / VS Code):** Copy `.env.example` to `.env` and add your key:
  ```env
  OPENAI_API_KEY=your_api_key_here
  ```
* **Google Colab:** Click the **key icon** (Secrets) in the left sidebar, add `OPENAI_API_KEY`, and enable notebook access.

> **Model note:** `gpt-4o-mini` is scheduled for shutdown on **January 14, 2027**; swap the model name in the notebook (e.g., to `gpt-6-luna` or another active model) when running after that date.

### 3. Run the notebook
Open `rag_using_langchain.ipynb` and run all cells top to bottom. Replace `video_id` with any 11-character YouTube ID that has English captions enabled.

## Known Limitations & Next Steps

* **Broad summaries:** Top-`k=4` similarity search misses middle sections when asked to summarize the whole video; full-context or staged summarization works better for global queries.
* **Mid-sentence chunks:** Joining transcript snippets with spaces removes line breaks, so chunks split on spaces rather than sentence boundaries.
* **In-memory index:** Persist FAISS locally with `.save_local()` / `.load_local()` to avoid re-embedding on every restart.
* **Error handling & evals:** Catch missing-language and IP-block errors beyond `TranscriptsDisabled`, add source timestamps as chunk metadata, and evaluate retrieval/faithfulness with a tool like Ragas.
