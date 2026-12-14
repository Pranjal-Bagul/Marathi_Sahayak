# MarathiSahayak – Multilingual RAG & NLP Intelligence Engine

An end-to-end **Marathi & English AI/ML pipeline** built with **LangGraph, LangChain, Hugging Face Transformers, FAISS, Scikit-learn, and FastAPI**. Designed for regional Indian language document intelligence—supporting Devanagari preprocessing, classical ML vs. Transformer NLP analysis, and cross-lingual Retrieval-Augmented Generation (RAG).

## Architecture

```mermaid
flowchart LR
    A[Marathi / English Text & Docs] --> B[Devanagari Unicode Cleaner]
    B --> C1[Scikit-learn TF-IDF Classifier]
    B --> C2[Hugging Face XLM-R NER & Sentiment]
    B --> D[Multilingual Embeddings + FAISS]
    D --> E[LangGraph Router]
    E -->|Q&A / Summarize| F[Gemini 2.5 Flash LLM]
    F --> G[FastAPI REST Endpoints]