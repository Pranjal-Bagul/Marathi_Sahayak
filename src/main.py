from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from src.ml_nlp import MarathiNLPAnalyzer
from src.rag_graph import MarathiRAGAgent

app = FastAPI(
    title="MarathiSahayak – Multilingual RAG & NLP API",
    description="End-to-end Marathi/English NLP (Classification, NER, Sentiment) & LangGraph RAG Pipeline",
    version="1.0.0"
)

nlp_engine: MarathiNLPAnalyzer | None = None
rag_agent: MarathiRAGAgent | None = None


@app.on_event("startup")
def startup_event():
    global nlp_engine, rag_agent
    nlp_engine = MarathiNLPAnalyzer()
    rag_agent = MarathiRAGAgent()


class TextRequest(BaseModel):
    text: str = Field(..., example="पुणे विद्यापीठाने विद्यार्थ्यांसाठी कृत्रिम बुद्धिमत्ता अभ्यासक्रम सुरू केले आहेत.")


class QueryRequest(BaseModel):
    query: str = Field(..., example="पुण्यात एआय संशोधन केंद्राबद्दल माहिती द्या")
    output_lang: str = Field(default="Marathi", example="Marathi")


class DocumentIngestRequest(BaseModel):
    title: str = Field(..., example="पुणे मेट्रो नवीन मार्गिका")
    text: str = Field(..., example="पुणे मेट्रोच्या नवीन टप्प्याचे काम वेगाने सुरू असून प्रवाशांना मोठा दिलासा मिळणार आहे.")
    category: str = Field(default="Infrastructure", example="Infrastructure")


@app.get("/")
def health_check():
    return {"status": "running", "service": "MarathiSahayak AI Engine"}


@app.post("/api/v1/nlp/analyze")
def analyze_text(req: TextRequest):
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="Input text cannot be empty.")
    return nlp_engine.full_analysis(req.text)


@app.post("/api/v1/rag/ask")
def ask_rag(req: QueryRequest):
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")
    try:
        return rag_agent.run(query=req.query, output_lang=req.output_lang)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"RAG Error: {str(e)}")


@app.post("/api/v1/rag/ingest")
def ingest_document(req: DocumentIngestRequest):
    rag_agent.add_document(title=req.title, text=req.text, category=req.category)
    return {"message": "Document indexed into FAISS vector store successfully.", "title": req.title}