import gensim.downloader as api

word2vec_model = api.load('word2vec-google-news-300')

two = word2vec_model['two']
three = word2vec_model['three']
four = word2vec_model['four']

diff = three - two
sum = four + diff

similar_words = word2vec_model.similar_by_vector(sum, topn=10)

for (word, similarity) in similar_words:
    print(f"{word}: {similarity:.4f}")