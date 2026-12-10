import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score
tickets = [
    "I was charged twice for my subscription",
    "The app crashes when I open settings",
    "Please reset my password, cannot log in",
    "Refund not received for cancelled order",
    "Error 500 when uploading a file",
    "How do I change my registered email"
]
cleaned_tickets = []
for ticket in tickets:
    ticket = ticket.lower()
    ticket = re.sub(r'[^\w\s]', '', ticket)
    cleaned_tickets.append(ticket)

print("Cleaned Tickets:")
for ticket in cleaned_tickets:
    print(ticket)
vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(cleaned_tickets)
print("\nTF-IDF Shape:", tfidf_matrix.shape)
feature_names = vectorizer.get_feature_names_out()
ticket_scores = tfidf_matrix[0].toarray()[0]
top_words = ticket_scores.argsort()[::-1][:5]
print("\nTop Words in Ticket 1:")
for index in top_words:
    if ticket_scores[index] > 0:
        print(feature_names[index], ":", round(ticket_scores[index], 3))

new_ticket = ["cannot log in to my account"]
new_ticket_vector = vectorizer.transform(new_ticket)
similarity_scores = cosine_similarity(
    new_ticket_vector, tfidf_matrix
)
best_match = similarity_scores.argmax()

print("\nSimilarity Result:")
print("Input Ticket:", new_ticket[0])
print("Most Similar Ticket:", tickets[best_match])
print("Similarity Score:", round(similarity_scores[0][best_match], 3))
data = [
    ("I was charged twice for payment", "billing"),
    ("My subscription payment failed", "billing"),
    ("Why was money deducted twice", "billing"),
    ("I need help with my invoice", "billing"),
    ("Payment was deducted incorrectly", "billing"),
    ("My billing amount is incorrect", "billing"),

    ("The application crashes frequently", "technical"),
    ("App is not opening properly", "technical"),
    ("I am getting error 500", "technical"),
    ("The application is very slow", "technical"),
    ("Settings page is not working", "technical"),
    ("Upload feature is showing an error", "technical"),

    ("I cannot login to my account", "account"),
    ("Please reset my password", "account"),
    ("I forgot my account password", "account"),
    ("How can I change my email", "account"),
    ("My login details are not working", "account"),
    ("I want to update my profile", "account"),

    ("I have not received my refund", "refund"),
    ("Please refund my cancelled order", "refund"),
    ("My refund is still pending", "refund"),
    ("I want my money back", "refund"),
    ("Refund amount was not credited", "refund"),
    ("When will I receive my refund", "refund"),

    ("I cannot upload my document", "upload"),
    ("File upload is failing", "upload"),
    ("Unable to attach my file", "upload"),
    ("Upload process is not working", "upload"),
    ("My document is not uploading", "upload"),
    ("File upload gives an error", "upload")
]

X = [item[0] for item in data]
y = [item[1] for item in data]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = make_pipeline(
    TfidfVectorizer(),
    LogisticRegression(max_iter=1000)
)

model.fit(X_train, y_train)
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)
print("\nLogistic Regression Accuracy:")
print(round(accuracy, 3))

print("\nTF-IDF Explanation:")
print("1. TF measures how frequently a word appears in a document.")
print("2. IDF gives less importance to common words.")
print("3. TF-IDF gives higher scores to important and unique words.")