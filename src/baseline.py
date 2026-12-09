import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import classification_report, accuracy_score

train = pd.read_csv("data/processed/train.csv").fillna("")
test = pd.read_csv("data/processed/test.csv").fillna("")

X_train = train["subject"] + " " + train["body"]
X_test = test["subject"] + " " + test["body"]

for target in ["category", "priority"]:
    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2),
        LogisticRegression(max_iter=1000),
    )
    model.fit(X_train, train[target])
    pred = model.predict(X_test)
    print(f"\n===== {target.upper()} =====")
    print("Accuracy:", round(accuracy_score(test[target], pred), 3))
    print(classification_report(test[target], pred))