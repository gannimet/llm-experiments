import gensim.downloader as api

word2vec_model = api.load('word2vec-google-news-300')

king = word2vec_model['king']
man = word2vec_model['man']
woman = word2vec_model['woman']

result_vector = woman + king - man

similar_words = word2vec_model.similar_by_vector(result_vector, topn=10)

for (word, similarity) in similar_words:
  print(f"{word}: {similarity:.4f}")