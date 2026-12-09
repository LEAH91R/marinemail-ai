import pandas as pd
from sklearn.model_selection import train_test_split
from pathlib import Path

SEED = 42
df = pd.read_json("data/raw/emails_raw.jsonl", lines=True)
df["subject"] = df["subject"].fillna("")

train, temp = train_test_split(df, test_size=0.30, stratify=df["category"], random_state=SEED)
val, test = train_test_split(temp, test_size=0.50, stratify=temp["category"], random_state=SEED)

out = Path("data/processed")
out.mkdir(parents=True, exist_ok=True)
for name, part in [("train", train), ("val", val), ("test", test)]:
    part.to_csv(out / f"{name}.csv", index=False, encoding="utf-8")
    print(f"{name}: {len(part)} emails")
    print(part["category"].value_counts().to_string(), "\n")