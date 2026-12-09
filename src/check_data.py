import pandas as pd

df = pd.read_json("data/raw/emails_raw.jsonl", lines=True)

print("Total emails:", len(df))

print("\n--- Emails per category ---")
print(df["category"].value_counts())

print("\n--- Priority per category ---")
print(pd.crosstab(df["category"], df["priority"]))

print("\n--- Duplicates ---")
print("Exact duplicate bodies:", df["body"].duplicated().sum())
print("Duplicate subjects:", df["subject"].duplicated().sum())

print("\n--- Empty fields ---")
print("Empty subject:", (df["subject"].str.strip() == "").sum())
print("Empty body:", (df["body"].str.strip() == "").sum())

print("\n--- Body length (words) ---")
print(df["body"].str.split().str.len().describe())

print("\n--- Leakage check: 'urgent' / 'asap' by priority ---")
text = (df["subject"] + " " + df["body"]).str.lower()
df["has_urgent"] = text.str.contains("urgent|asap")
print(pd.crosstab(df["priority"], df["has_urgent"]))