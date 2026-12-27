import os
import random
import math
def load_reviews(path):
    reviews = []
    sentiment_ratings = []
    product_types = []
    helpfulness_ratings = []
    with open(path) as fp:
        for line in fp.readlines()[1:]: #skip header
            fields = line.rstrip().split('\t')
            reviews.append(fields[0])
            sentiment_ratings.append(fields[1])
            product_types.append(fields[2])
            helpfulness_ratings.append(fields[3])
    return reviews, sentiment_ratings, product_types, helpfulness_ratings

reviews, sentiment_ratings, product_types, helpfulness_ratings = load_reviews('data.txt')

print
#### Normal encoder ####

class TextEncoder:
    '''Turn texts into sparse one-hot rows over a vocabulary of the most frequenct words'''
    def __init__(self, vocab_size = 5000):
        self._vocab_size = vocab_size
        self._type_list = []
        self._word_to_index = {}

    def tokenise(self, text):
        '''Split a text into tokens on whitespace '''
        return text.split()

    def fit_vocabulary(self, texts): #improve this
        '''Build vocab from most frequent words.'''
        counts = {}
        for text in texts:
            for word in self.tokenise(text):
                counts[word] = counts.get(word, 0) + 1  # Count the word
        pairs = sorted([(count, word) for word, count in counts.items()], reverse = True)
        self._type_list = [word for count, word in pairs[:self._vocab_size]]
        self._word_to_index = {}
        for k in range(len(self._type_list)):
            self._word_to_index[self._type_list[k]] = k # word --> column


    def __len__(self):
        return len(self._type_list)

    def __getitem__(self, k):
        return self._type_list[k]

    def index(self, word):
        '''the column of word, or None if word not in vocab'''
        return self._word_to_index.get(word)

    def one_hot_encode(self, texts):
        '''A list with one sorted list of columns per text.'''
        M = []
        for text in texts:
            row = set()
            for word in self.tokenise(text):
                if word in self._word_to_index: #Just vocab words
                    row.add(self._word_to_index[word])
            M.append(sorted(row))
        return M

    def decode(self, row):
        '''The words for columns in sparse row'''
        return [self[k] for k in row]
    
    def one_hot(c, n_classes):
        vector = [0] * n_classes

    def sparse_one_hot(self, token_list):
        M = []
        for tokens in token_list:
            row = set()
            for word in tokens:
                if word in self._word_to_index:
                    row.add(self._word_to_index[word])
            M.append(sorted(row))
        return M


### subclass with stopwords removed ###
class StopwordEncoder(TextEncoder):
    '''A TextEncoder subclass that ignores stop words.'''

    def __init__(self, stopwords, vocab_size = 5000):
        super().__init__(vocab_size)
        self._stopwords = set(stopwords)

    def tokenise(self, text):
        return [w for w in super().tokenise(text) if w not in self._stopwords]

### subclass that only uses tokens made of letters ###
class CleanEncoder(TextEncoder):
    '''A TextEncoder subclass that only uses tokens made of letters.'''
    def tokenise(self,text):
        tokens = []
        for token in super().tokenise(text):
            if int(token.isalpha()) == 1:
                tokens.append(token)
        return tokens

#How many reviews
n_reviews = len(reviews)
n_positive_reviews = sentiment_ratings.count('positive')
print(f'there are {n_reviews} reviews, of which {n_positive_reviews} are positive')


## splitting into train (80%), dev (10%) and test (10%)
random.seed(1)
train_ints = random.sample(range(len(reviews)), int(len(reviews) * 0.8))
train_set = set(train_ints) #no duplicates
other_ints = [i for i in range(len(reviews)) if i not in train_set]
random.shuffle(other_ints)
n_dev = int(len(reviews) * 0.1)
#n_test = int((len(reviews) * 0.1)+1)

dev_ints = other_ints[:n_dev]
test_ints = other_ints[n_dev:]
train_texts = [reviews[i] for i in train_ints]
train_labels = [product_types[i] for i in train_ints]
dev_texts = [reviews[i] for i in dev_ints]
dev_labels = [product_types[i] for i in dev_ints]
test_texts = [reviews[i] for i in test_ints]
test_labels = [product_types[i] for i in test_ints]
print(set(train_labels))

# Encoding, option 1
enc = TextEncoder()
enc.fit_vocabulary(train_texts)
#print(len(enc), [enc[j] for j in range(len(enc))]) 
#print(enc.index("food"), enc.index("service")) 

# one-hot encode
M_train = enc.one_hot_encode(train_texts)
M_dev = enc.one_hot_encode(dev_texts)
M_test = enc.one_hot_encode(test_texts)
y_train = []
y_dev = [int(dev_labels[i] == 'automotive') for i in dev_ints]
y_test = [int(test_labels[i] == 'automotive') for i in test_ints]




