# Loading data, cleaning, splitting sets

import os
import random
def load_reviews(path):
    reviews = []
    sentiment_ratings = []
    product_types = []
    helpfulness_ratings = []
    with open(path) as fp:
        for line in fp.readlines()[1:]: #skip header
            fields = line.rstrip().split('\t')
            if fields[0].strip() == '':
                continue # skip rows that are blank
            reviews.append(fields[0])
            sentiment_ratings.append(fields[1])
            product_types.append(fields[2])
            helpfulness_ratings.append(fields[3])

    return reviews, sentiment_ratings, product_types, helpfulness_ratings

reviews, sentiment_ratings, product_types, helpfulness_ratings = load_reviews('data.txt')

#How many reviews and product types
print('Number of reviews:', len(reviews))
print('Number of product types:', len(set(product_types)))
print('Product types:', sorted(set(product_types)))



## splitting into train (80%), dev (10%) and test (10%)
random.seed(1)
train_ints = random.sample(range(len(reviews)), int(len(reviews) * 0.8))
train_set = set(train_ints) #no duplicates
other_ints = [i for i in range(len(reviews)) if i not in train_set]
random.shuffle(other_ints)
n_dev = int(len(reviews) * 0.1)
n_test = int((len(reviews) * 0.1)+1)

dev_ints = other_ints[:n_dev]
test_ints = other_ints[n_test:]

train_texts = [reviews[i] for i in train_ints]
train_labels = [product_types[i] for i in train_ints]
dev_texts = [reviews[i] for i in dev_ints]
dev_labels = [product_types[i] for i in dev_ints]
test_texts = [reviews[i] for i in test_ints]
test_labels = [product_types[i] for i in test_ints]