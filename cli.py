import pickle
import re

# Load saved models
nb_model = pickle.load(open("nb_model.pkl", "rb"))
lr_model = pickle.load(open("lr_model.pkl", "rb"))
tfidf = pickle.load(open("tfidf.pkl", "rb"))

def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)
    return text

def predict(text, model):
    cleaned = clean_text(text)
    vectorized = tfidf.transform([cleaned])
    prediction = model.predict(vectorized)[0]
    confidence = model.predict_proba(vectorized)[0]
    label = "REAL" if prediction == 1 else "FAKE"
    conf_score = confidence[prediction] * 100
    return label, conf_score

def main():
    print("="*50)
    print("   FAKE NEWS DETECTOR")
    print("="*50)
    print("Type a news headline or article text.")
    print("Type 'quit' to exit.\n")

    while True:
        text = input("Enter news text: ").strip()
        
        if text.lower() == "quit":
            print("Goodbye!")
            break
        
        if not text:
            print("Please enter some text!\n")
            continue

        print("\nChoose model:")
        print("1. Naive Bayes")
        print("2. Logistic Regression")
        print("3. Both")
        choice = input("Enter choice (1/2/3): ").strip()

        print()
        if choice == "1":
            label, conf = predict(text, nb_model)
            print(f"Naive Bayes:          {label} ({conf:.2f}% confidence)")
        elif choice == "2":
            label, conf = predict(text, lr_model)
            print(f"Logistic Regression:  {label} ({conf:.2f}% confidence)")
        elif choice == "3":
            label1, conf1 = predict(text, nb_model)
            label2, conf2 = predict(text, lr_model)
            print(f"Naive Bayes:          {label1} ({conf1:.2f}% confidence)")
            print(f"Logistic Regression:  {label2} ({conf2:.2f}% confidence)")
        else:
            print("Invalid choice!")
        print()

if __name__ == "__main__":
    main()