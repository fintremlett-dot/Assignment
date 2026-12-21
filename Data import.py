# Loading data, cleaning, splitting sets

import os
#reviews = []
#sentiment_ratings = []
#product_types = []
#helpfulness_ratings = []

#with open("C:/Users/fintr/OneDrive/Year 5/Computational 1/Assignment/data.txt", 'r', encoding = 'utf-8') as file:
#    for line in file.readlines()[1:]:
#        fields = line.rstrip().split('\t')
#        reviews.append(fields[0])
#        sentiment_ratings.append(fields[1])
#        product_types.append(fields[2])
#        helpfulness_ratings.append(fields[3])

#print(reviews[:10])
#print(helpfulness_ratings[:10])

def load_reviews(path):
    reviews = []
    sentiment_ratings = []
    product_types = []
    helpfulness_ratings = []
    with open(path) as fp:
        for line in fp.readlines()[1:]:
            fields = line.rstrip().split('\t')
            reviews.append(fields[0])
            sentiment_ratings.append(fields[1])
            product_types.append(fields[2])
            helpfulness_ratings.append(fields[3])
    return reviews, sentiment_ratings, product_types, helpfulness_ratings

reviews, sentiment_ratings, product_types, helpfulness_ratings = load_reviews('C:/Users/fintr/OneDrive/Year 5/Computational 1/Assignment/data.txt')

#How many reviews
n_reviews = len(reviews)
n_positive_reviews = sentiment_ratings.count('positive')
print(f'there are {n_reviews} reviews, of which {n_positive_reviews} are positive')
