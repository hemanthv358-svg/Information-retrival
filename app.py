import pandas as pd
import numpy as np
from rank_bm25 import BM25Okapi

print("Loading dataset...")
df = pd.read_csv("Expanded_Indian_Travel_Dataset.csv")

print("Columns:", list(df.columns))

# Rename to simpler internal names
df = df.rename(columns={
    "Destination Name": "destination",
    "State": "state",
    "Region": "region",
    "Category": "category",
    "Popular Attraction": "popular_attraction",
    "Accessibility": "accessibility",
    "Nearest Airport": "nearest_airport",
    "Nearest Railway Station": "nearest_railway"
})

# Build corpus from the text columns we have
corpus_series = (
    df["destination"].fillna("") + " " +
    df["state"].fillna("") + " " +
    df["region"].fillna("") + " " +
    df["category"].fillna("") + " " +
    df["popular_attraction"].fillna("") + " " +
    df["accessibility"].fillna("") + " " +
    df["nearest_airport"].fillna("") + " " +
    df["nearest_railway"].fillna("")
)

corpus = corpus_series.tolist()
print(f"Total destinations in corpus: {len(corpus)}")

print("Building BM25 index...")
tokenized_corpus = [doc.lower().split() for doc in corpus]
bm25 = BM25Okapi(tokenized_corpus)
print("Index ready.\n")

def retrieve_places(user_query, top_k=5):
    tokenized_query = user_query.lower().split()
    scores = bm25.get_scores(tokenized_query)

    top_idxs = np.argsort(scores)[-top_k:][::-1]

    results = []
    for rank, idx in enumerate(top_idxs, start=1):
        row = df.iloc[idx]
        results.append({
            "rank": rank,
            "destination": row["destination"],
            "state": row["state"],
            "region": row["region"],
            "category": row["category"],
            "snippet": corpus[idx][:220] + "...",
            "score": float(scores[idx])
        })
    return results

if __name__ == "__main__":
    print("BM25 India Tourism Search (type 'exit' to quit)")
    while True:
        q = input("\nDescribe the place you want (query): ").strip()
        if q.lower() in ["exit", "quit"]:
            print("Goodbye!")
            break
        if not q:
            print("Please enter a non-empty query.")
            continue

        results = retrieve_places(q, top_k=5)
        if not results:
            print("No results found.")
            continue

        for r in results:
            loc = ", ".join(x for x in [r["region"], r["state"]] if x)
            print("-" * 90)
            print(f"Rank: {r['rank']}  |  Score: {r['score']:.4f}")
            print(f"Destination: {r['destination']}  |  State/Region: {loc}")
            print(f"Category: {r['category']}")
            print("Snippet :", r["snippet"])
        print("-" * 90)