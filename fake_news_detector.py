import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import pickle

# 1. LOAD DATA 
print("Loading data...")
fake = pd.read_csv("Fake.csv")
true = pd.read_csv("True.csv")

fake["label"] = 0
true["label"] = 1

df = pd.concat([fake, true], ignore_index=True)

# Dataset inspection
print("\n--- Initial Data (Fake.csv Head) ---")
print(fake.head())
print("\n--- Initial Data Info ---")
print(fake.info())
print("\n--- Missing Values ---")
print(fake.isnull().sum())
print("\n--- Dataset Shape ---")
print(f"Fake articles: {fake.shape[0]}")
print(f"Real articles: {true.shape[0]}")
print(f"Total articles: {fake.shape[0] + true.shape[0]}")

#2. PREPROCESSING 
print("Preprocessing...")
df["content"] = df["title"] + " " + df["text"]
df = df[["content", "label"]]
df = df.dropna()
df["content"] = df["content"].str.lower()
df["content"] = df["content"].str.replace(r"[^a-z\s]", "", regex=True)

#3. CLASS DISTRIBUTION CHART
print("Generating class distribution chart...")
plt.figure(figsize=(6, 5))
counts = df['label'].value_counts()
plt.bar(['Fake (0)', 'Real (1)'], [counts[0], counts[1]], color=['steelblue', 'lightblue'])
plt.title('Class Distribution of Dataset')
plt.xlabel('Label')
plt.ylabel('Number of Articles')
plt.tight_layout()
plt.savefig('class_distribution.png')
plt.show()
print(f"Class Distribution - Fake: {counts[0]}, Real: {counts[1]}")

#4. SPLIT DATA 
X = df["content"]
y = df["label"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

print(f"\nDataset Split:")
print(f"Training samples:   {len(X_train)}")
print(f"Testing samples:    {len(X_test)}")

#5. TF-IDF VECTORIZATION
print("\nVectorizing with TF-IDF...")
tfidf = TfidfVectorizer(max_features=5000, stop_words="english")
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

# 6. TRAIN MODELS
print("\nTraining Naive Bayes...")
nb_model = MultinomialNB()
nb_model.fit(X_train_tfidf, y_train)

print("Training Logistic Regression...")
lr_model = LogisticRegression(max_iter=1000, random_state=42)
lr_model.fit(X_train_tfidf, y_train)

#7. EVALUATE MODELS
def evaluate_model(name, model, X_test, y_test):
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    print(f"\n{'='*50}")
    print(f"  {name} Results")
    print(f"{'='*50}")
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"F1 Score:  {f1:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["Fake", "Real"]))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    return acc, prec, rec, f1, y_pred

nb_acc, nb_prec, nb_rec, nb_f1, nb_pred = evaluate_model(
    "Naive Bayes", nb_model, X_test_tfidf, y_test)
lr_acc, lr_prec, lr_rec, lr_f1, lr_pred = evaluate_model(
    "Logistic Regression", lr_model, X_test_tfidf, y_test)

#8. CONFUSION MATRIX CHARTS
print("\nGenerating confusion matrix charts...")

def plot_confusion_matrix(y_test, y_pred, title, filename):
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Fake', 'Real'],
                yticklabels=['Fake', 'Real'])
    plt.title(title)
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.tight_layout()
    plt.savefig(filename)
    plt.show()

plot_confusion_matrix(y_test, nb_pred,
    'Confusion Matrix - Naive Bayes', 'confusion_matrix_nb.png')
plot_confusion_matrix(y_test, lr_pred,
    'Confusion Matrix - Logistic Regression', 'confusion_matrix_lr.png')

#9. MODEL COMPARISON CHART
print("Generating model comparison chart...")
metrics = ['Accuracy', 'Precision', 'Recall', 'F1 Score']
nb_scores = [nb_acc, nb_prec, nb_rec, nb_f1]
lr_scores = [lr_acc, lr_prec, lr_rec, lr_f1]

x = np.arange(len(metrics))
width = 0.35

fig, ax = plt.subplots(figsize=(9, 6))
bars1 = ax.bar(x - width/2, nb_scores, width, label='Naive Bayes', color='steelblue')
bars2 = ax.bar(x + width/2, lr_scores, width, label='Logistic Regression', color='lightblue')
ax.set_xlabel('Metric')
ax.set_ylabel('Score')
ax.set_title('Model Performance Comparison')
ax.set_xticks(x)
ax.set_xticklabels(metrics)
ax.set_ylim(0.85, 1.02)
ax.legend()
for bar in bars1:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002,
            f'{bar.get_height():.3f}', ha='center', va='bottom', fontsize=9)
for bar in bars2:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002,
            f'{bar.get_height():.3f}', ha='center', va='bottom', fontsize=9)
plt.tight_layout()
plt.savefig('model_comparison.png')
plt.show()

# 10. SAVE MODELS
print("\nSaving models...")
pickle.dump(nb_model, open("nb_model.pkl", "wb"))
pickle.dump(lr_model, open("lr_model.pkl", "wb"))
pickle.dump(tfidf, open("tfidf.pkl", "wb"))
print("Done! All models and charts saved.")

# 11. ROC CURVE (Naive Bayes vs Logistic Regression)
from sklearn.metrics import roc_curve, auc

print("\nGenerating ROC curve...")

# Probabilities for the positive class (Real = 1)
y_prob_nb = nb_model.predict_proba(X_test_tfidf)[:, 1]
y_prob_lr = lr_model.predict_proba(X_test_tfidf)[:, 1]

# ROC points
fpr_nb, tpr_nb, _ = roc_curve(y_test, y_prob_nb)
fpr_lr, tpr_lr, _ = roc_curve(y_test, y_prob_lr)

# AUC scores
auc_nb = auc(fpr_nb, tpr_nb)
auc_lr = auc(fpr_lr, tpr_lr)

# Plot ROC
plt.figure(figsize=(8, 6))
plt.plot(fpr_nb, tpr_nb, label=f'Naive Bayes (AUC = {auc_nb:.3f})')
plt.plot(fpr_lr, tpr_lr, label=f'Logistic Regression (AUC = {auc_lr:.3f})')
plt.plot([0, 1], [0, 1], 'k--', label='Random Guess')

plt.title('ROC Curve Comparison: Naive Bayes vs Logistic Regression')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("roc_curve_comparison.png")
plt.show()

print(f"ROC curve saved as roc_curve_comparison.png")


