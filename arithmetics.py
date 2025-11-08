import gensim.downloader as api

word2vec_model = api.load('word2vec-google-news-300')

uncle = word2vec_model['uncle']
man = word2vec_model['man']
woman = word2vec_model['woman']

result_vector = uncle - man + woman

similar_words = word2vec_model.similar_by_vector(result_vector, topn=10)

for (word, similarity) in similar_words:
  print(f"{word}: {similarity:.4f}")