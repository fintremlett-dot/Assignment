import numpy as np
import random
import Features
def relu(z):
    if z > 0:
        return z
    else:
        return 0

def relu_slope(z):
    if z > 0:
        return 1
    else:
        return 0

def softmax(z):
    z = z - np.max(z)
    return np.exp(z) / np.sum(np.exp(z))

def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def cross_entropy_loss(scores, labels): #loss for softmax
    losses = []
    for k in range(len(labels)):
        q = softmax(scores[k])
        losses.append(-np.log2(max(q[labels[k]], 1e-15))) #making stable
    return sum(losses) / len(losses)
    

def cross_entropy_grad(scores, labels):
    n = len(labels)
    grad = []
    for k in range(n):
        q = softmax(scores[k])
        error = list(q)
        error[labels[k]] -= 1
        # average grads over batch
        error = [value / n for value in error]
        grad.append(error)
    return grad

def predict_proba(model, X):
    return [sigmoid(row[0]) for row in model.forward(X)]

def predict(model, X):
    return [int(p > 0.5) for p in predict_proba(model, X)]


class Linear:
    '''A layer that gives n_out scores for each example: one row of weights and one bias per output'''
    def __init__(self, n_in, n_out):
        self.weight = [[random.random() for j in range(n_in)] for c in range(n_out)]
        self.bias = [random.random() for c in range(n_out)]

    def forward(self, X):
        ''' Forward pass: input x weight + bias'''
        self.inputs = X
        scores = []
        for x in X:
            z = np.matmul(self.weight, x)
            for c in range(len(z)):
                z[c] += self.bias[c]
            scores.append(z)
        return scores
        
    def backward(self, grad):
        '''Backpropogation algorithm'''
        n_out = len(self.weight)
        n_in = len(self.weight[0])
        self.weight_grad = [[0] * n_in for c in range(n_out)]
        self.bias_grad = [0] * n_out
        for k in range(len(self.inputs)):
            for c in range(n_out):
                for j in range(n_in):
                    self.weight_grad[c][j] += grad[k][c] * self.inputs[k][j]
                self.bias_grad[c] += grad[k][c]
        return [np.matmul(np.transpose(self.weight), g) for g in grad]
    
    def update(self, lr):
        '''update function using derivatives, previous weights and lr'''
        for c in range(len(self.weight)):
            for j in range(len(self.weight[c])):
                self.weight[c][j] -= lr * self.weight_grad[c][j]
            self.bias[c] -= lr * self.bias_grad[c]

class ReLU:
    '''A layer that applies relu to every number. This is a hidden layer. Has no weights.'''
    def forward(self, X):
        self.inputs = X
        return [[relu(v) for v in row] for row in X]

    def backward(self, grad):
        result = []
        for k in range(len(grad)):
            result.append([grad[k][j] * relu_slope(self.inputs[k][j]) for j in range(len(grad[k]))])
        return result

    def update(self, lr):
        pass

class SparseLinear(Linear):
    '''A linear layer whose inputs are sparse one-hot vectors'''
    def forward(self, X):
        self.inputs = X
        scores = []
        for row in X:
            z = list(self.bias)
            for c in range(len(z)):
                for j in row:
                    z[c] += self.weight[c][j] #adds the weight of each word present
            scores.append(z)
        return scores

    def backward(self, grad):
        n_out = len(self.weight)
        n_in = len(self.weight[0])
        self.weight_grad = [[0] * n_in for c in range(n_out)]
        self.bias_grad = [0] * n_out
        for k in range(len(self.inputs)):
            for c in range(n_out):
                for j in self.inputs[k]:
                    self.weight_grad[c][j] += grad[k][c]
                self.bias_grad[c] += grad[k][c]

#No gradient is passed back as this is the first layer

class Sequential:
    '''A list of layers, one after another.'''
    def __init__(self, layers):
        self.layers = layers

    def forward(self, X):
        for layer in self.layers:
            X = layer.forward(X)
        return X

    def backward(self, grad):
        for layer in reversed(self.layers):
            grad = layer.backward(grad)
        return grad

    def update(self, lr):
        for layer in self.layers:
            layer.update(lr)

# Making the network
def make_network(vocab_size, n_hidden, num_classes):
    return Sequential([
        SparseLinear(vocab_size, n_hidden),
        ReLU(),
        Linear(n_hidden, num_classes)
    ])


