# tokenisation, encoding

import math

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
        
    
#### Test ####
tiny = ["the food was good", "the service was bad", "good food good service", "bad food"]
enc = TextEncoder()
enc.fit_vocabulary(tiny)
print(len(enc), [enc[j] for j in range(len(enc))]) #should return 6 and ['good', 'food', 'was', 'the', 'service', 'bad']
print(enc.index("food"), enc.index("service")) #returns 1 4






#### Auxiliary functions ####
def dot(a, b):
    # dot product of two lists of the same length
    total = 0
    for i in range(len(a)):
        total += a[i] * b[i]
    return total

def mat_vec(matrix, vector):
    # matrix-vector multiplication (dot product of each row with the vector)
    result = []
    for row in matrix:
        result.append(dot(row, vector))
    return result

def transpose(matrix):
    # the rows of the matrix turned into columns
    return [[row[j] for row in matrix] for j in range(len(matrix[0]))]

def sigmoid(z):
    return 1 / (1 + math.exp(-z))

def softmax(z):
    exps = [math.exp(value) for value in z]
    total = sum(exps)
    return [e / total for e in exps]


##### The network ####
class Linear:
    ''' A layer that gives n_out scores for each example: one row of weights and one bias per output '''
    def __init__(self, n_in, n_out):
        self.weights = [[random.random() for j in range(n_in)] for c in range(n_out)]
    
    def forward(self, X):
        ''' Performs out forward pass: weights x inputs + bias'''
        self.inputs = X           # Need for backward pass
        scores = []
        for x in X:
            z = mat_vec(self.weight, x)
            for c in range(len(z)):
                z[c] += self.bias[c]
            scores.append(z)
        return scores

    def backward