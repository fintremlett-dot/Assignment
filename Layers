import numpy as np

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
            z = 