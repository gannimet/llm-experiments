import gensim.downloader as api
import numpy
import matplotlib.pyplot as plt

word2vec_model = api.load('word2vec-google-news-300')

word_pairs = [
    ("dog", "dogs"),
    ("tree", "trees"),
    ("explanation", "explanations"),
    ("mouse", "mice"),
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

number_words = ["zero", "one", "two", "three", "four", "five", "plenty", "lots", "millions", "plural"]
dot_products = []

for number_word in number_words:
    number_embedding = word2vec_model[number_word]
    dot_product = numpy.vdot(avg_plurality_vector, number_embedding)
    dot_products.append(dot_product)
    print(f"{number_word}: {dot_product:.4f}")
    
plt.bar(number_words, dot_products)
plt.gcf().canvas.manager.set_window_title("Word2Vec")
plt.xlabel("Number word")
plt.ylabel("Dot product with plurality vector")
plt.tight_layout()
plt.show()