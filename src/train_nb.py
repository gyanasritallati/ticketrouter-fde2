import yaml, joblib, mlflow
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

config = yaml.safe_load(open("params.yaml"))["train"]
train = pd.read_csv("data/processed/train.csv")
test = pd.read_csv("data/processed/test.csv")

model = Pipeline([
    ("tfidf", TfidfVectorizer(
        max_features=config["max_features"],
        ngram_range=(config["ngram_min"], config["ngram_max"]),
        sublinear_tf=True)),
    ("classifier", MultinomialNB()),
])

mlflow.set_tracking_uri("sqlite:////content/drive/MyDrive/TicketRouter-FDE-v2/mlflow/mlflow.db")
mlflow.set_experiment("ticket-router-fde")

with mlflow.start_run(run_name="tfidf-naive-bayes"):
    model.fit(train["text"], train["queue"])
    pred = model.predict(test["text"])
    scores = {"accuracy": accuracy_score(test["queue"], pred),
              "f1_score": f1_score(test["queue"], pred, average="weighted")}
    mlflow.log_param("algorithm", "MultinomialNB")
    scores["precision"] = precision_score(test["queue"], pred, average="weighted")
    scores["recall"] = recall_score(test["queue"], pred, average="weighted")
    mlflow.log_metrics(scores)
    joblib.dump(model, "models/ticket_router_nb.pkl")
    print(scores)
