import torch
import torch.nn as nn
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

sentences = [
    "king queen man woman",
    "computer laptop keyboard technology",
    "king is a powerful man",
    "woman is a queen"
]

words = set()

for sentence in sentences:
    for word in sentence.lower().split():
        words.add(word)

word_to_id = {word: i for i, word in enumerate(words)}

embedding = nn.Embedding(len(word_to_id), 50)

def find_similar_words(target_word, top_n=5):
    target_vector = embedding.weight[word_to_id[target_word]]

    similarities = []

    for word, index in word_to_id.items():
        if word != target_word:
            vector = embedding.weight[index]
            score = torch.nn.functional.cosine_similarity(
                target_vector.unsqueeze(0),
                vector.unsqueeze(0)
            )
            similarities.append((word, score.item()))

    similarities.sort(key=lambda x: x[1], reverse=True)

    return similarities[:top_n]


print("5 similar words to king:")
print(find_similar_words("king"))

print("\n5 similar words to computer:")
print(find_similar_words("computer"))

king = embedding.weight[word_to_id["king"]]
man = embedding.weight[word_to_id["man"]]
woman = embedding.weight[word_to_id["woman"]]

result = king - man + woman

print("\nKing - Man + Woman:")
print(result[:5].detach().numpy())

def sentence_vector(sentence):
    vectors = []

    for word in sentence.lower().split():
        if word in word_to_id:
            vectors.append(embedding.weight[word_to_id[word]].detach().numpy())

    return np.mean(vectors, axis=0)
sentence1 = "king is a powerful man"
sentence2 = "woman is a queen"
vector1 = sentence_vector(sentence1)
vector2 = sentence_vector(sentence2)

similarity = cosine_similarity(
    [vector1],
    [vector2]
)

print("\nSentence similarity:")
print(similarity[0][0])