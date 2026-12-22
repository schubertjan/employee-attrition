from pickle import load
import pandas as pd


with open("best.model", "rb") as f:
    pipeline = load(f)
x = pd.read_csv("test.csv")

submission = x[["id"]]
del x["id"]

probs = pipeline.predict_proba(x)[:, 1]
print(probs[:5])

submission["attrition"] = probs
print(f"nrows: {submission.shape[0]}")

submission.to_csv("submission.csv", index=False)
