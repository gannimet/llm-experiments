import gensim.downloader as api
import numpy

word2vec_model = api.load('word2vec-google-news-300')

word_pairs = [
    ("dog", "dogs"),
    ("tree", "trees"),
    ("explanation", "explanations"),
    ("car", "cars"),
    ("marathon", "marathons"),
    ("game", "games"),
    ("foot", "feet"),
    ("operation", "operations"),
]

plurality_vectors = []

for (singular, plural) in word_pairs:
    sing_embedding = word2vec_model[singular]
    plur_embedding = word2vec_model[plural]
    diff_vector = plur_embedding - sing_embedding
    plurality_vectors.append(diff_vector)
    
avg_plurality_vector = numpy.mean(plurality_vectors, axis=0)

new_singular_word = word2vec_model['mouse']
predicted_plural_word = new_singular_word + avg_plurality_vector

similar_words = word2vec_model.similar_by_vector(predicted_plural_word, topn=10)

for (word, similarity) in similar_words:
  print(f"{word}: {similarity:.4f}")