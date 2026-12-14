import re
import unicodedata
import pandas as pd

def clean_marathi_text(text: str) -> str:
    """Normalize Unicode and remove noise while preserving Devanagari script and basic punctuation."""
    if not isinstance(text, str):
        return ""
    # Normalize Unicode (NFC keeps Devanagari matras intact)
    text = unicodedata.normalize("NFC", text)
    # Remove URLs and HTML tags
    text = re.sub(r"http\S+|www\S+|<.*?>", "", text)
    # Keep Devanagari block (\u0900-\u097F), English alphanumerics, spaces, and basic sentence markers
    text = re.sub(r"[^\u0900-\u097Fa-zA-Z0-9\s.,!?।]", " ", text)
    # Collapse extra whitespace
    text = re.sub(r"\s+", " ", text).strip()
    return text

def load_and_clean_dataset(csv_path: str = "data/marathi_corpus.csv") -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df["clean_text"] = df["text"].apply(clean_marathi_text)
    df["combined"] = df["title"].apply(clean_marathi_text) + " - " + df["clean_text"]
    return df

if __name__ == "__main__":
    df = load_and_clean_dataset()
    print(f"Loaded {len(df)} records. Sample cleaned text:\n{df['clean_text'].iloc[0]}")