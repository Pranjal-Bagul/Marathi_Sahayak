import warnings
warnings.filterwarnings("ignore")

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from transformers import pipeline
from src.preprocess import load_and_clean_dataset, clean_marathi_text


class MarathiNLPAnalyzer:
    def __init__(self, csv_path: str = "data/marathi_corpus.csv"):
        # 1. Train Classical ML Topic Classifier (Char N-gram TF-IDF + Logistic Regression)
        df = load_and_clean_dataset(csv_path)
        self.classifier = Pipeline([
            ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), max_features=5000)),
            ("clf", LogisticRegression(max_iter=1000, C=2.0))
        ])
        self.classifier.fit(df["combined"], df["category"])
        self.classes = list(self.classifier.classes_)

        # 2. Load Lightweight Multilingual Transformer Pipelines (lazy/cached on first run)
        print("Loading Hugging Face multilingual NER & Sentiment models...")
        self.ner_pipe = pipeline(
            "ner",
            model="Davlan/xlm-roberta-base-ner-hrl",
            aggregation_strategy="simple"
        )
        self.sentiment_pipe = pipeline(
            "sentiment-analysis",
            model="lxyuan/distilbert-base-multilingual-cased-sentiments-student"
        )

    def predict_category(self, text: str) -> dict:
        cleaned = clean_marathi_text(text)
        pred = self.classifier.predict([cleaned])[0]
        probs = self.classifier.predict_proba([cleaned])[0]
        confidence = round(float(max(probs)), 4)
        return {"category": pred, "confidence": confidence}

    def extract_entities(self, text: str) -> list:
        cleaned = clean_marathi_text(text)
        raw_entities = self.ner_pipe(cleaned)
        return [
            {
                "entity": ent["word"].strip(),
                "label": ent["entity_group"],
                "score": round(float(ent["score"]), 4)
            }
            for ent in raw_entities
        ]

    def analyze_sentiment(self, text: str) -> dict:
        cleaned = clean_marathi_text(text)[:512]
        res = self.sentiment_pipe(cleaned)[0]
        return {"sentiment": res["label"], "score": round(float(res["score"]), 4)}

    def full_analysis(self, text: str) -> dict:
        return {
            "cleaned_text": clean_marathi_text(text),
            "topic": self.predict_category(text),
            "sentiment": self.analyze_sentiment(text),
            "entities": self.extract_entities(text)
        }


if __name__ == "__main__":
    analyzer = MarathiNLPAnalyzer()
    sample = "पुणे विद्यापीठाने विद्यार्थ्यांसाठी कृत्रिम बुद्धिमत्ता आणि पायथनचे नवीन अभ्यासक्रम सुरू केले आहेत."
    result = analyzer.full_analysis(sample)
    print("\n--- NLP Analysis Result ---")
    print("Topic:", result["topic"])
    print("Sentiment:", result["sentiment"])
    print("Entities:", result["entities"])