import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix
import pickle
import seaborn as sns
import matplotlib.pyplot as plt

CSV_FILE   = "hackarate_data.csv"
MODEL_FILE = "hackarate_model.pkl"
LABEL_FILE = "hackarate_labels.pkl"

def train():
    print("📂 Loading data...")
    df = pd.read_csv(CSV_FILE)
    print(f"   {len(df)} samples, {df['label'].value_counts().to_dict()}")

    X = df.drop('label', axis=1).values
    y = df['label'].values

    le = LabelEncoder()
    y_encoded = le.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )

    print("\n🏋️  Training Random Forest...")
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=15,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = (y_pred == y_test).mean() * 100
    print(f"\n✅ Accuracy: {acc:.1f}%")
    print("\n📊 Per-move breakdown:")
    print(classification_report(y_test, y_pred, target_names=le.classes_))

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d',
                xticklabels=le.classes_, yticklabels=le.classes_,
                cmap='Reds')
    plt.title("HACKARATE — Confusion Matrix")
    plt.tight_layout()
    plt.savefig("hackarate_confusion.png")
    print("📈 Confusion matrix saved to hackarate_confusion.png")

    # Save model
    with open(MODEL_FILE, 'wb') as f:
        pickle.dump(model, f)
    with open(LABEL_FILE, 'wb') as f:
        pickle.dump(le, f)

    print(f"\n🥋 Model saved to {MODEL_FILE}")

if __name__ == "__main__":
    train()