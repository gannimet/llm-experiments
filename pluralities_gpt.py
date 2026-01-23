import numpy
import matplotlib.pyplot as plt
from utils import get_token_embedding, model_name

word_pairs = [
    # Strictly singular/plural
    ("dog", "dogs"),
    ("tree", "trees"),
    ("explanation", "explanations"),
    ("mouse", "mice"),
    ("marathon", "marathons"),
    ("game", "games"),
    ("foot", "feet"),
    ("operation", "operations"),
    # More abstract pairs
    # ("few", "many"),
    # ("small", "large"),
    # ("tiny", "huge"),
    # ("little", "big"),
    # ("seldom", "often"),
    # ("rarely", "frequent"),
]

plurality_vectors = []

for (singular, plural) in word_pairs:
    sing_embedding = get_token_embedding(singular)
    plur_embedding = get_token_embedding(plural)
    diff_vector = plur_embedding - sing_embedding
    plurality_vectors.append(diff_vector)
    
avg_plurality_vector = numpy.mean(plurality_vectors, axis=0)

number_words = [
    "zero", "one", "two", "three",
    # "four", "five", "plenty", "lots", "millions"
]
dot_products = []

for number_word in number_words:
    number_embedding = get_token_embedding(number_word)
    dot_product = numpy.vdot(avg_plurality_vector, number_embedding)
    dot_products.append(dot_product)
    print(f"{number_word}: {dot_product:.4f}")

plt.bar(number_words, dot_products)
plt.gcf().canvas.manager.set_window_title(model_name)
plt.xlabel("Number word")
plt.ylabel("Dot product with plurality vector")
plt.tight_layout()
plt.show()