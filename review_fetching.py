import os, re, argparse
import pandas as pd, numpy as np
from datetime import datetime, timedelta
from google_play_scraper import reviews, Sort
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
import ollama

RAW_DIR = "data/raw"
PROC_DIR = "data/processed"
OUT_DIR = "output/reports"
for d in [RAW_DIR, PROC_DIR, OUT_DIR]:
    os.makedirs(d, exist_ok=True)

APP_PACKAGE = "com.grofers.customerapp"
embedder = SentenceTransformer("all-MiniLM-L6-v2")


def fetch_reviews(n=2000):
    all_reviews = []
    result, token = reviews(APP_PACKAGE, lang="en", country="in",
                            sort=Sort.NEWEST, count=n)
    all_reviews.extend(result)
    while token:
        more, token = reviews(APP_PACKAGE, lang="en", country="in",
                              sort=Sort.NEWEST, count=n,
                              continuation_token=token)
        all_reviews.extend(more)

        df_tmp = pd.DataFrame(more)
        if df_tmp.empty:
            break

        oldest = pd.to_datetime(df_tmp["at"]).dt.date.min()

        if oldest <= pd.to_datetime("2024-06-01").date():
            print("[INFO] reached June 1, 2024 → stopping fetch")
            break
    df = pd.DataFrame(all_reviews)[["content", "score", "at"]]
    df.rename(columns={"at": "date"}, inplace=True)
    df["date"] = pd.to_datetime(df["date"]).dt.date
    df = df[df["date"] >= pd.to_datetime("2024-06-01").date()]
    df.head(20).to_csv("debug_raw.csv", index=False)
    return df


def clean_text(t):
    t = str(t).lower()
    return re.sub(r"[^a-z0-9\s]", " ", t).strip()

def mistral_label(examples):
    prompt = "Summarize these reviews into ONE topic:\n" + "\n".join(examples)
    resp = ollama.chat(model="mistral:instruct",
                           messages=[{"role": "user", "content": prompt}])
    return resp['message']['content'].strip().replace("\n", " ")


def run_pipeline(target_date):
    target_date = datetime.fromisoformat(target_date).date()
    raw_file = f"{RAW_DIR}/{target_date}.csv"
    proc_file = f"{PROC_DIR}/{target_date}.csv"
    out_file = f"{OUT_DIR}/trend_{target_date}.csv"

    if not os.path.exists(raw_file):
        df_raw = fetch_reviews()
        for d, g in df_raw.groupby("date"):
            g.to_csv(f"{RAW_DIR}/{d}.csv", index=False)

    df = pd.read_csv(raw_file)
    df["cleaned"] = df["content"].apply(clean_text)
    df.head(20).to_csv("debug_cleaned.csv", index=False)
    df.to_csv(proc_file, index=False)
    emb = embedder.encode(df["cleaned"].tolist(), show_progress_bar=True)
    np.save(proc_file.replace(".csv", "_emb.npy"), emb)

    n_clusters = 8
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    df["cluster"] = kmeans.fit_predict(emb)

    for c in range(n_clusters):
        df[df["cluster"] == c].head(5).to_csv(f"debug_cluster_{c}.csv", index=False)

    labels = {}
    for c in range(n_clusters):
        sample = df[df["cluster"] == c]["cleaned"].head(5).tolist()
        labels[c] = mistral_label(sample)
    df["topic"] = df["cluster"].map(labels)
    df.to_csv(proc_file, index=False)

    start = target_date - timedelta(days=30)
    dfs = []
    for d in pd.date_range(start, target_date):
        f = f"{PROC_DIR}/{d.date()}.csv"
        if os.path.exists(f):
            tmp = pd.read_csv(f)
            tmp["date"] = d.date()
            dfs.append(tmp)

    if dfs:
        all_df = pd.concat(dfs)
        trend = all_df.groupby(["topic", "date"]).size().unstack(fill_value=0)
        trend.head(10).to_csv("debug_trend_sample.csv")
        trend.to_csv(out_file)
    else:
        print("no data found")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", required=False, help="target date YYYY-MM-DD")
    args = parser.parse_args()

    if args.date:
        target = args.date
    else:
        target = (datetime.now() - timedelta(days=1)).strftime("%Y-%m-%d")


    run_pipeline(target)

