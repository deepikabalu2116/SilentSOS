"""Train on earlier sessions, test on the latest session."""
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

from common import DATA_FILE, LABELS, MODEL_FILE
from features import improve

if not DATA_FILE.exists():
    raise SystemExit("No data yet. Run collect.py first.")

data = pd.read_csv(DATA_FILE, dtype={"session": str})
sessions = sorted(data["session"].unique())
if len(sessions) < 2:
    raise SystemExit("Run collect.py at least twice (one is kept for testing).")

train = data[data["session"] != sessions[-1]]
test = data[data["session"] == sessions[-1]]
for name, part in (("training", train), ("test", test)):
    missing = set(LABELS) - set(part["label"])
    if missing:
        raise SystemExit(f"Missing classes in {name} data: {sorted(missing)}")

cols = [f"f{i}" for i in range(42)]
model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit([improve(r) for r in train[cols].values], train["label"])
pred = model.predict([improve(r) for r in test[cols].values])
print("Results on the unseen session:\n")
print(classification_report(test["label"], pred, labels=LABELS, zero_division=0))
print("Confusion matrix (rows = true, columns = predicted)")
print(pd.DataFrame(confusion_matrix(test["label"], pred, labels=LABELS),
                   index=LABELS, columns=LABELS).to_string())

joblib.dump(model, MODEL_FILE)
print("\nSaved", MODEL_FILE.name)
