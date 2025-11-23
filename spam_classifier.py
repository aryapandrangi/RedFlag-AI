import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

print("--- 🚩 Initializing RedFlag: AI Spam Detection ---")
url = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"
print(f"Downloading dataset from: {url}...")
cols = ['label', 'message']
data = pd.read_csv(url, sep='\t', names=cols, header=None)
data['label_num'] = data.label.map({'ham': 0, 'spam': 1})

vect = CountVectorizer()
X = data.message
y = data.label_num
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=1)
X_train_dtm = vect.fit_transform(X_train)
X_test_dtm = vect.transform(X_test)

nb = MultinomialNB()
nb.fit(X_train_dtm, y_train)
accuracy = nb.score(X_test_dtm, y_test) * 100
print(f"✅ Model Trained! Accuracy: {accuracy:.2f}%")

print("📊 Generating Performance Chart...")
predictions = nb.predict(X_test_dtm)
cm = confusion_matrix(y_test, predictions, labels=nb.classes_)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Normal', 'Spam'])
disp.plot(cmap=plt.cm.Blues)
plt.title(f"Model Performance (Acc: {accuracy:.1f}%)")
plt.savefig('model_performance.png')
print(f"📸 Chart saved as 'model_performance.png'")

def predict_message(message):
    simple_dtm = vect.transform([message])
    prediction = nb.predict(simple_dtm)
    return "⚠️ SPAM DETECTED" if prediction[0] == 1 else "✅ Normal Message"

if __name__ == "__main__":
    print("\nType a message to test (or 'quit' to exit):")
    while True:
        user_input = input("\n📝 Enter Message: ")
        if user_input.lower() == 'quit': break
        print(f"AI Diagnosis: {predict_message(user_input)}")