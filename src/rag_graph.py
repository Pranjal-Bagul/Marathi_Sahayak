import os
from typing import TypedDict, List
from dotenv import load_dotenv
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, END
from src.preprocess import load_and_clean_dataset, clean_marathi_text

load_dotenv()


class AgentState(TypedDict):
    query: str
    output_lang: str
    intent: str
    context_docs: List[dict]
    answer: str


class MarathiRAGAgent:
    def __init__(self, csv_path: str = "data/marathi_corpus.csv"):
        print("Building multilingual FAISS vector index...")
        df = load_and_clean_dataset(csv_path)
        docs = [
            Document(
                page_content=row["combined"],
                metadata={"id": int(row["id"]), "title": row["title"], "category": row["category"]}
            )
            for _, row in df.iterrows()
        ]

        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
        )
        self.vectorstore = FAISS.from_documents(docs, self.embeddings)

        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        self.llm = ChatGoogleGenerativeAI(
            model="gemini-3.8-flash",
            api_key=api_key,
            vertexai=False,
            temperature=0.2
        )
        self.graph = self._build_graph()

    def add_document(self, title: str, text: str, category: str = "General"):
        cleaned = clean_marathi_text(f"{title} - {text}")
        doc = Document(
            page_content=cleaned,
            metadata={"id": 999, "title": title, "category": category}
        )
        self.vectorstore.add_documents([doc])

    def _classify_intent(self, state: AgentState) -> AgentState:
        q = state["query"].lower()
        summary_keywords = ["summarize", "summary", "सारांश", "थोडक्यात", "overview"]
        intent = "summarize" if any(k in q for k in summary_keywords) else "qa"
        return {**state, "intent": intent}

    def _retrieve_context(self, state: AgentState) -> AgentState:
        results = self.vectorstore.similarity_search(state["query"], k=3)
        docs = [
            {
                "title": d.metadata.get("title", "Untitled"),
                "category": d.metadata.get("category", "General"),
                "content": d.page_content
            }
            for d in results
        ]
        return {**state, "context_docs": docs}

    def _generate_response(self, state: AgentState) -> AgentState:
        context_block = "\n\n".join(
            [f"[{d['category']}] {d['title']}: {d['content']}" for d in state["context_docs"]]
        )
        task_instruction = (
            "Provide a concise 3-bullet executive summary of the retrieved documents."
            if state["intent"] == "summarize"
            else "Answer the user's question accurately using ONLY the provided context."
        )

        prompt = f"""You are MarathiSahayak, an AI assistant specializing in Marathi and English document intelligence.
Task: {task_instruction}
Target Output Language: {state['output_lang']} (Write the entire response in {state['output_lang']}).
If the answer is not in the context, clearly state that in {state['output_lang']}.

Context Documents:
{context_block}

User Query: {state['query']}
Response:"""

        try:
            raw_content = self.llm.invoke(prompt).content
            if isinstance(raw_content, list):
                content = "".join(
                    b.get("text", "") if isinstance(b, dict) else str(b) for b in raw_content
                )
            else:
                content = str(raw_content)
        except Exception as e:
            print("LLM unavailable:", e)
            top = state["context_docs"][0]
            content = f"LLM unavailable. Most relevant passage:\n{top['content']}"

        return {**state, "answer": content}
        

    def _build_graph(self):
        workflow = StateGraph(AgentState)
        workflow.add_node("classify_intent", self._classify_intent)
        workflow.add_node("retrieve_context", self._retrieve_context)
        workflow.add_node("generate_response", self._generate_response)

        workflow.set_entry_point("classify_intent")
        workflow.add_edge("classify_intent", "retrieve_context")
        workflow.add_edge("retrieve_context", "generate_response")
        workflow.add_edge("generate_response", END)
        return workflow.compile()

    def run(self, query: str, output_lang: str = "Marathi") -> dict:
        initial_state: AgentState = {
            "query": query,
            "output_lang": output_lang,
            "intent": "",
            "context_docs": [],
            "answer": ""
        }
        result = self.graph.invoke(initial_state)
        return {
            "query": result["query"],
            "detected_intent": result["intent"],
            "output_language": result["output_lang"],
            "answer": result["answer"],
            "sources": result["context_docs"]
        }