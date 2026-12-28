from Layers import cross_entropy_grad, cross_entropy_loss, make_network, Linear, Sequential
from Features import enc, num_classes, X_train, X_dev, y_train, y_dev

import random
import matplotlib.pyplot as plt

# Weights initialisation
def small_start(model):
    for layer in model.layers:
        if isinstance(layer, Linear):
            layer.weight = [[random.gauss(0, 0.1) for value in row] for row in layer.weight]
            layer.bias = [0 for value in layer.bias] 

def train(model, X_train, y_train, X_dev, y_dev, lr = 0.01, n_epochs = 1000, batch_size = 50):
    '''Train the model on the training reviews; return the training and development loss after each epoch.'''
    train_history = []
    dev_history = []
    for epoch in range(n_epochs):
        # shuffling
        indices = list(range(len(y_train)))
        random.shuffle(indices) 
        for start in range(0, len(indices), batch_size):
            batch_indices = indices[start:start + batch_size]
            
            X_batch = [X_train[i] for i in batch_indices]
            y_batch = [y_train[i] for i in batch_indices]

            batch_scores = model.forward(X_batch)
            grad = cross_entropy_grad(batch_scores, y_batch)
            model.backward(grad)
            model.update(lr)

        # Loss after each epoch:
        train_loss = cross_entropy_loss(model.forward(X_train), y_train)
        dev_loss = cross_entropy_loss(model.forward(X_dev), y_dev)
        train_history.append(train_loss)
        dev_history.append(dev_loss)
        print('epoch', epoch + 1, ' training loss', round(train_loss, 3), ' development loss', round(dev_loss, 3))
    return train_history, dev_history

# Test

#random.seed(1)
#hidden_size = 64
#model = make_network(len(enc), hidden_size, num_classes)
#small_start(model)
#train_history, dev_history = train(model, X_train, y_train, X_dev, y_dev, lr = 0.01, n_epochs = 20, batch_size=50)
#plt.plot(train_history, label = 'Training')
#plt.plot(dev_history, label = 'Development')

#plt.xlabel('Epoch')
#plt.ylabel('Cross-entropy loss')
#plt.legend()
#plt.show()



