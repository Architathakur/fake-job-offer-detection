import argparse
import json
import random
import re
from html.parser import HTMLParser
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import Dense, Dropout, Embedding, LSTM
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer
from torch.optim import AdamW
from torch.utils.data import DataLoader, TensorDataset
from transformers import DistilBertForSequenceClassification, DistilBertTokenizer


TEXT_COLUMNS = [
    "title",
    "location",
    "description",
    "requirements",
    "company_profile",
    "benefits",
]

MODEL_NAME = "distilbert-base-uncased"
DEFAULT_MAX_LENGTH = 256
DEFAULT_SEED = 42


class MLStripper(HTMLParser):
    def __init__(self):
        super().__init__()
        self.fed = []

    def handle_data(self, data):
        self.fed.append(data)

    def get_data(self):
        return "".join(self.fed)


def strip_html(html):
    stripper = MLStripper()
    try:
        stripper.feed(str(html))
        return stripper.get_data()
    except Exception:
        return str(html)


def clean_text(text):
    if pd.isna(text):
        return ""
    text = strip_html(text)
    text = re.sub(r"http\S+|www\S+", "", str(text))
    text = re.sub(r"<[^>]+>", "", text)
    text = text.lower()
    return re.sub(r"\s+", " ", text).strip()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(device_name="auto"):
    if device_name == "cpu":
        return torch.device("cpu")
    if device_name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available.")
        return torch.device("cuda")
    if device_name == "mps":
        if not (getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()):
            raise RuntimeError("MPS was requested but is not available.")
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_dataset(data_path):
    df = pd.read_csv(data_path)
    required = set(TEXT_COLUMNS + ["fraudulent"])
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    df["full_text"] = ""
    for column in TEXT_COLUMNS:
        df["full_text"] += df[column].fillna("") + " "
    df["full_text"] = df["full_text"].apply(clean_text)
    return df


def describe_lengths(df):
    word_lengths = df["full_text"].str.split().str.len()
    percentiles = word_lengths.describe(percentiles=[0.5, 0.75, 0.9, 0.95, 0.975, 0.99])
    return {key: float(value) for key, value in percentiles.to_dict().items()}


def metric_dict(y_true, y_pred):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
    }


def train_logistic_regression(X_train, X_test, y_train, y_test):
    tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=2)
    X_train_tfidf = tfidf.fit_transform(X_train)
    X_test_tfidf = tfidf.transform(X_test)

    model = LogisticRegression(max_iter=1000, random_state=DEFAULT_SEED)
    model.fit(X_train_tfidf, y_train)
    predictions = model.predict(X_test_tfidf)
    return metric_dict(y_test, predictions), classification_report(y_test, predictions, zero_division=0)


def train_lstm(X_train, X_test, y_train, y_test, seed):
    tokenizer = Tokenizer(num_words=5000, oov_token="<OOV>")
    tokenizer.fit_on_texts(X_train)

    X_train_seq = tokenizer.texts_to_sequences(X_train)
    X_test_seq = tokenizer.texts_to_sequences(X_test)
    X_train_pad = pad_sequences(X_train_seq, maxlen=200, padding="post")
    X_test_pad = pad_sequences(X_test_seq, maxlen=200, padding="post")

    X_train_lstm, X_val_lstm, y_train_lstm, y_val_lstm = train_test_split(
        X_train_pad,
        y_train.to_numpy(),
        test_size=0.2,
        random_state=seed,
        stratify=y_train,
    )

    model = Sequential(
        [
            Embedding(5000, 128, input_length=200),
            LSTM(64, return_sequences=True),
            Dropout(0.2),
            LSTM(32),
            Dropout(0.2),
            Dense(16, activation="relu"),
            Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(optimizer=Adam(learning_rate=0.001), loss="binary_crossentropy", metrics=["accuracy"])
    model.fit(
        X_train_lstm,
        y_train_lstm,
        epochs=5,
        batch_size=32,
        validation_data=(X_val_lstm, y_val_lstm),
        callbacks=[EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True)],
        verbose=2,
    )

    predictions = (model.predict(X_test_pad, verbose=0) > 0.5).astype(int).flatten()
    return metric_dict(y_test, predictions), classification_report(y_test, predictions, zero_division=0)


def tokenize_texts(texts, tokenizer, max_length):
    return tokenizer(
        texts.tolist(),
        max_length=max_length,
        padding=True,
        truncation=True,
        return_tensors="pt",
    )


def evaluate_distilbert(model, data_loader, device):
    model.eval()
    predictions = []
    labels_out = []
    with torch.no_grad():
        for batch in data_loader:
            input_ids, attention_mask, labels = [item.to(device) for item in batch]
            outputs = model(input_ids, attention_mask=attention_mask)
            preds = torch.argmax(outputs.logits, dim=1)
            predictions.extend(preds.detach().cpu().numpy())
            labels_out.extend(labels.detach().cpu().numpy())
    return np.array(labels_out), np.array(predictions)


def train_distilbert(
    X_train,
    X_test,
    y_train,
    y_test,
    class_weights,
    max_length,
    epochs,
    patience,
    batch_size,
    learning_rate,
    seed,
    output_dir,
    device_name,
    trainable_distilbert_layers,
):
    tokenizer = DistilBertTokenizer.from_pretrained(MODEL_NAME)
    X_train_bert, X_val_bert, y_train_bert, y_val_bert = train_test_split(
        X_train.reset_index(drop=True),
        y_train.reset_index(drop=True),
        test_size=0.2,
        random_state=seed,
        stratify=y_train,
    )

    train_encodings = tokenize_texts(X_train_bert, tokenizer, max_length)
    val_encodings = tokenize_texts(X_val_bert, tokenizer, max_length)
    test_encodings = tokenize_texts(X_test.reset_index(drop=True), tokenizer, max_length)

    train_dataset = TensorDataset(
        train_encodings["input_ids"],
        train_encodings["attention_mask"],
        torch.tensor(y_train_bert.to_numpy(), dtype=torch.long),
    )
    val_dataset = TensorDataset(
        val_encodings["input_ids"],
        val_encodings["attention_mask"],
        torch.tensor(y_val_bert.to_numpy(), dtype=torch.long),
    )
    test_dataset = TensorDataset(
        test_encodings["input_ids"],
        test_encodings["attention_mask"],
        torch.tensor(y_test.to_numpy(), dtype=torch.long),
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)
    test_loader = DataLoader(test_dataset, batch_size=batch_size)

    device = get_device(device_name)
    print(f"Using device for DistilBERT: {device}")
    model = DistilBertForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)
    if trainable_distilbert_layers < 6:
        for parameter in model.distilbert.parameters():
            parameter.requires_grad = False
        if trainable_distilbert_layers > 0:
            for layer in model.distilbert.transformer.layer[-trainable_distilbert_layers:]:
                for parameter in layer.parameters():
                    parameter.requires_grad = True
        for parameter in model.pre_classifier.parameters():
            parameter.requires_grad = True
        for parameter in model.classifier.parameters():
            parameter.requires_grad = True
    trainable_parameters = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    total_parameters = sum(parameter.numel() for parameter in model.parameters())
    print(
        "Trainable DistilBERT parameters: "
        f"{trainable_parameters:,}/{total_parameters:,} "
        f"(last {trainable_distilbert_layers} transformer layers plus classifier)"
    )
    model.to(device)

    optimizer = AdamW((parameter for parameter in model.parameters() if parameter.requires_grad), lr=learning_rate)
    weight_tensor = torch.tensor([class_weights[0], class_weights[1]], dtype=torch.float, device=device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weight_tensor)

    best_val_f1 = -1.0
    best_state = None
    epochs_without_improvement = 0
    history = []

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for step, batch in enumerate(train_loader, start=1):
            input_ids, attention_mask, labels = [item.to(device) for item in batch]
            optimizer.zero_grad()
            outputs = model(input_ids, attention_mask=attention_mask)
            loss = loss_fn(outputs.logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            if step % 100 == 0 or step == len(train_loader):
                print(f"Epoch {epoch + 1}/{epochs} - batch {step}/{len(train_loader)}")

        val_labels, val_predictions = evaluate_distilbert(model, val_loader, device)
        val_f1 = f1_score(val_labels, val_predictions, zero_division=0)
        avg_loss = total_loss / max(len(train_loader), 1)
        history.append({"epoch": epoch + 1, "loss": float(avg_loss), "val_f1": float(val_f1)})
        print(f"Epoch {epoch + 1}/{epochs} - loss: {avg_loss:.4f} - val_f1: {val_f1:.4f}")

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                print(f"Early stopping after {epoch + 1} epochs; best validation F1: {best_val_f1:.4f}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(device)

    test_labels, test_predictions = evaluate_distilbert(model, test_loader, device)
    metrics = metric_dict(test_labels, test_predictions)
    report = classification_report(test_labels, test_predictions, zero_division=0)

    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    return metrics, report, history, str(device), trainable_parameters, total_parameters


def get_class_weights(y_train):
    classes = np.array([0, 1])
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
    return {int(label): float(weight) for label, weight in zip(classes, weights)}


def file_sizes(output_dir):
    sizes = {}
    if not output_dir.exists():
        return sizes
    for path in sorted(output_dir.iterdir()):
        if path.is_file():
            sizes[path.name] = path.stat().st_size
    return sizes


def main():
    parser = argparse.ArgumentParser(description="Train and compare fake-job detection models.")
    parser.add_argument("--data-path", default="fake_job_postings.csv")
    parser.add_argument("--output-dir", default="model")
    parser.add_argument("--metrics-path", default="model_metrics.json")
    parser.add_argument("--max-length", type=int, default=DEFAULT_MAX_LENGTH)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    parser.add_argument(
        "--trainable-distilbert-layers",
        type=int,
        default=6,
        choices=range(0, 7),
        metavar="[0-6]",
        help="Number of final DistilBERT transformer layers to fine-tune; 6 means all layers.",
    )
    parser.add_argument(
        "--skip-baselines",
        action="store_true",
        help="Reuse existing Logistic Regression and LSTM metrics from --metrics-path.",
    )
    args = parser.parse_args()

    set_seed(args.seed)
    output_dir = Path(args.output_dir)
    metrics_path = Path(args.metrics_path)

    print("Loading and cleaning dataset...")
    df = load_dataset(args.data_path)
    length_summary = describe_lengths(df)
    print("Cleaned posting word-length summary:")
    print(json.dumps(length_summary, indent=2))
    print(f"DistilBERT tokenizer max_length: {args.max_length}")

    X = df["full_text"]
    y = df["fraudulent"]
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=args.seed,
        stratify=y,
    )
    print(f"Train set: {len(X_train)}, Test set: {len(X_test)}, Test positives: {int(y_test.sum())}")

    class_weights = get_class_weights(y_train)
    print(f"Class weights: {class_weights}")

    if args.skip_baselines and metrics_path.exists():
        results = json.loads(metrics_path.read_text())
        results.setdefault("models", {})
        results.setdefault("training", {})
        print(f"Reusing baseline metrics from {metrics_path.resolve()}")
    else:
        results = {
            "dataset": {
                "rows": int(len(df)),
                "test_rows": int(len(X_test)),
                "test_positives": int(y_test.sum()),
                "fraud_rate": float(y.mean()),
                "word_length_summary": length_summary,
            },
            "training": {},
            "models": {},
        }

    results["dataset"] = {
        "rows": int(len(df)),
        "test_rows": int(len(X_test)),
        "test_positives": int(y_test.sum()),
        "fraud_rate": float(y.mean()),
        "word_length_summary": length_summary,
    }
    results["training"].update(
        {
            "seed": args.seed,
            "distilbert_max_length": args.max_length,
            "distilbert_epochs_requested": args.epochs,
            "distilbert_early_stopping_monitor": "validation_f1",
            "class_weights": class_weights,
        }
    )

    if args.skip_baselines:
        missing_baselines = {"Logistic Regression", "LSTM"} - set(results["models"])
        if missing_baselines:
            raise ValueError(f"Cannot skip baselines; missing metrics for: {sorted(missing_baselines)}")
        print("\nSkipping Logistic Regression and LSTM training.")
        for model_name in ["Logistic Regression", "LSTM"]:
            model_results = results["models"][model_name]
            print(
                f"{model_name}: "
                f"Accuracy {model_results['accuracy'] * 100:.2f}%, "
                f"F1 {model_results['f1_score'] * 100:.2f}%"
            )
    else:
        print("\nTraining Logistic Regression...")
        lr_metrics, lr_report = train_logistic_regression(X_train, X_test, y_train, y_test)
        results["models"]["Logistic Regression"] = {**lr_metrics, "classification_report": lr_report}
        metrics_path.write_text(json.dumps(results, indent=2))
        print(json.dumps(lr_metrics, indent=2))
        print(lr_report)

        print("\nTraining LSTM...")
        lstm_metrics, lstm_report = train_lstm(X_train, X_test, y_train, y_test, args.seed)
        results["models"]["LSTM"] = {**lstm_metrics, "classification_report": lstm_report}
        metrics_path.write_text(json.dumps(results, indent=2))
        print(json.dumps(lstm_metrics, indent=2))
        print(lstm_report)

    print("\nFine-tuning DistilBERT...")
    bert_metrics, bert_report, bert_history, device, trainable_parameters, total_parameters = train_distilbert(
        X_train,
        X_test,
        y_train,
        y_test,
        class_weights,
        args.max_length,
        args.epochs,
        args.patience,
        args.batch_size,
        args.learning_rate,
        args.seed,
        output_dir,
        args.device,
        args.trainable_distilbert_layers,
    )
    results["training"]["distilbert_device"] = device
    results["training"]["distilbert_history"] = bert_history
    results["training"]["distilbert_trainable_layers"] = args.trainable_distilbert_layers
    results["training"]["distilbert_trainable_parameters"] = int(trainable_parameters)
    results["training"]["distilbert_total_parameters"] = int(total_parameters)
    results["models"]["DistilBERT"] = {**bert_metrics, "classification_report": bert_report}
    results["model_files"] = file_sizes(output_dir)
    print(json.dumps(bert_metrics, indent=2))
    print(bert_report)

    metrics_path.write_text(json.dumps(results, indent=2))
    print("\nModel comparison:")
    for model_name, model_results in results["models"].items():
        print(
            f"{model_name}: "
            f"Accuracy {model_results['accuracy'] * 100:.2f}%, "
            f"F1 {model_results['f1_score'] * 100:.2f}%"
        )
    print(f"\nSaved trained model to {output_dir.resolve()}")
    print(f"Saved metrics to {metrics_path.resolve()}")
    print("Saved model file sizes:")
    print(json.dumps(results["model_files"], indent=2))


if __name__ == "__main__":
    main()
