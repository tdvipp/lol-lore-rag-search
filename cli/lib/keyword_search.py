import math
import string
from pathlib import Path
import json
import pickle
import os
from typing import Counter

from nltk.stem import PorterStemmer

CACHE_PATH = Path("cache")
DATA_PATH = Path("data")
BIO_DATA_PATH = DATA_PATH / "templated_bios.jsonl"
STORIES_DATA_PATH = DATA_PATH / "templated_stories.jsonl"
STOPWORDS_PATH = DATA_PATH / "stopwords.txt"

class InvertedIndex:
    index: dict[str, set[str]] = {}
    docmap: dict[str, str] = {}
    term_frequencies: dict[str, Counter] = {}

    def __init__(self) -> None:
        self.stopwords = _load_stopwords(STOPWORDS_PATH)
        self.stemmer = PorterStemmer()
        self.punctuation_trans = str.maketrans("", "", string.punctuation)

    def __add_document(self, doc_id, text):
        tokens = [self.stemmer.stem(token) \
            for token in text.lower().translate(self.punctuation_trans).strip().split() \
                if token not in self.stopwords]
        for token in tokens:
            self.index.setdefault(token, set()).add(doc_id)
        self.term_frequencies.setdefault(doc_id, Counter()).update(tokens)
        self.docmap[doc_id] = text

    def get_tf(self, doc_id, term):
        if not isinstance(term, str):
            raise ValueError("term must be a single string")
        if doc_id not in self.term_frequencies:
            return 0
        if term not in self.term_frequencies[doc_id]:
            return 0
        return self.term_frequencies[doc_id][term]

    def get_idf(self, term):
        if not isinstance(term, str):
            raise ValueError("term must be a single string")
        if term not in self.index:
            return 0
        return math.log((len(self.docmap) + 1) / (len(self.index[term]) + 1))
    
    def get_tfidf(self, doc_id, term):
        tf = self.get_tf(doc_id, term)
        idf = self.get_idf(term)
        # print(f"TF: {tf}, IDF: {idf}")
        return tf * idf

    def get_documents(self, term):
        doc_ids = self.index.get(term, set())
        return sorted(list(doc_ids))

    def build(self) -> None:
        bios = _load_jsonl(BIO_DATA_PATH)
        stories = _load_jsonl(STORIES_DATA_PATH)
        for bio in bios:
            self.__add_document(f"bio_{bio['doc_id']}", bio["information"])
        for story in stories:
            self.__add_document(f"story_{story['doc_id']}", story["information"])

    def save(self) -> None:
        os.makedirs(CACHE_PATH, exist_ok=True)
        with open(CACHE_PATH / "index.pkl", "wb") as f:
            pickle.dump(self.index, f)
        with open(CACHE_PATH / "docmap.pkl", "wb") as f:
            pickle.dump(self.docmap, f)
        with open(CACHE_PATH / "term_frequencies.pkl", "wb") as f:
            pickle.dump(self.term_frequencies, f)

    def load(self) -> None:
        os.makedirs(CACHE_PATH, exist_ok=True)
        try:
            with open(CACHE_PATH / "index.pkl", "rb") as f:
                self.index = pickle.load(f)
            with open(CACHE_PATH / "docmap.pkl", "rb") as f:
                self.docmap = pickle.load(f)
            with open(CACHE_PATH / "term_frequencies.pkl", "rb") as f:
                self.term_frequencies = pickle.load(f)
        except FileNotFoundError:
            print("Inverted index not found. Please build the index first.")
            exit(1)
        except Exception as e:
            raise Exception(f"Failed to load inverted index: {e}")


def _load_stopwords(path: Path) -> set[str]:
    stopwords = set()
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            stopwords.add(line.strip())
    return stopwords

def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
