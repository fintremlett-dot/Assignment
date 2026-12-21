# Loading data, cleaning, splitting sets

import os
import random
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

#def clean(texts, labels): 

## splitting into train (80%), dev (10%) and test (10%)
random.seed(1)
train_ints = random.sample(range(len(reviews)), int(len(reviews) * 0.8))
train_set = set(train_ints) #no duplicates
other_ints = [i for i in range(len(reviews)) if i not in train_set]
random.shuffle(other_ints)
n_dev = int(len(reviews) * 0.1)
n_test = int((len(reviews) * 0.1)+1)
#print(n_test)
#print(n_dev)
#other_total = n_test + n_dev
#print(other_total + len(train_ints))
dev_ints = other_ints[:n_dev]
test_ints = other_ints[n_test:]

