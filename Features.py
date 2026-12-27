# tokenisation, encoding
from Data import reviews, product_types, train_texts, dev_texts, test_texts
import numpy as np
import random
# Converting product names into numeric labels
class_names = sorted(set(product_types))
num_classes = len(class_names)

labels = [class_names.index(name) for name in product_types]
print(class_names)
print(labels[:10])

# splitting - using stratified splitting
def split_data(reviews, labels, seed=1):
    random.seed(1)
    train_indices = []
    dev_indices = []
    test_indices = []
    for c in range(num_classes):
        indices = [i for i in range(len(labels)) if labels[i] == c] #all values
        random.shuffle(indices)
        n = len(indices)
        n_train = int(n * 0.8)
        n_dev = int(n * 0.1)
        train_indices.extend(indices[:n_train])
        dev_indices.extend(indices[n_train:n_train+n_dev])
        test_indices.extend(indices[n_train+n_dev:])
    random.shuffle(train_indices)
    random.shuffle(dev_indices)
    random.shuffle(test_indices)
    
    def select(indices):
        return ([reviews[i] for i in indices],
                [labels[i] for i in indices])
    return (select(train_indices), select(dev_indices), select(test_indices))

(train_texts, y_train), \
(dev_texts, y_dev), \
(test_texts, y_test) = split_data(reviews, labels)


#### Normal encoder ####

class TextEncoder:
    '''Turn texts into sparse one-hot rows over a vocabulary of the most frequenct words'''
    def __init__(self, vocab_size = 3000): #alterable vocabsize
        self._vocab_size = vocab_size
        self._type_list = []
        self._word_to_index = {}

    def tokenise(self, text):
        '''Split a text into tokens on whitespace '''
        return text.lower().split()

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
        '''A list with one sorted list of columns per text (sparse representation).'''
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
        return [self._type_list[k] for k in row]
    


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

#### Test ####
tiny = ["the food was good", "the service was bad", "good food good service", "bad food"]
enc = TextEncoder()
enc.fit_vocabulary(tiny)
print(len(enc), [enc[j] for j in range(len(enc))]) #should return 6 and ['good', 'food', 'was', 'the', 'service', 'bad']
print(enc.index("food"), enc.index("service")) #returns 1 4

stop = StopwordEncoder(['the', 'a', 'and', 'was'], vocab_size=4)
print(stop.tokenise('the food was good and the service was bad'))
stop.fit_vocabulary(tiny)
print([stop[j] for j in range(len(stop))])

print(CleanEncoder().tokenise('i pad $ 20 for 2 pizzas! n nthe best.'))


##### Training on amazon reviews ######
enc = TextEncoder(vocab_size=3000) # easily changebale
enc.fit_vocabulary(train_texts) #vocab only trained on train texts

X_train = enc.one_hot_encode(train_texts)
X_dev = enc.one_hot_encode(dev_texts)
X_test = enc.one_hot_encode(test_texts)
print('Vocabulary size:', len(enc))


