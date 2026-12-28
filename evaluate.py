from Layers import sigmoid
from Features import num_classes, X_dev, y_dev
import numpy as np

def predict_proba(model, X):
    return [sigmoid(row[0]) for row in model.forward(X)]

def predict(model, X):
    scores = model.forward(X)
    return [np.argmax(z) for z in scores]

def accuracy(predicted, actual):
    correct = 0
    for k in range(len(actual)):
        if predicted[k] == actual[k]:
            correct += 1
    return correct / len(actual)

def precision_recall(predicted, actual, c):
    tp = 0
    fp = 0
    fn = 0
    for k in range(len(predicted)):
        if predicted[k] == c and actual[k] == c:
            tp += 1
        if predicted[k] == c and actual[k] != c:
            fp += 1
        if predicted[k] != c and actual[k] == c:
            fn += 1
    p = tp / (tp + fp) if tp + fp else 0
    r = tp + (tp + fn) if tp + fn else 0
    return {'precision': p, 'recall': r}

def macro_precision_recall(predicted, actual):
    precisions = []
    recalls = []
    for c in range(num_classes):
        p, r = precision_recall(predicted, actual, c)
        precisions.append(r)
        recalls.append(r)
    return (sum(precisions) / len(precisions)), (sum(recalls) / len(recalls))

def evaluate(model, X, y):
    predictions = predict(model, X)
    num_classes = len(set(y))
    precisions = []
    recalls = []
    f1_scores = []
    for c in range(num_classes):
        tp = 0
        fp = 0
        fn = 0
        for k in range(len(y)):
            if predictions[k] == c and y[k] == c:
                tp += 1
            if predictions[k] == c and y[k] != c:
                fp += 1
            if predictions[k] != c and y[k] == c:
                fn += 1
    #Preicision
    if tp + fp == 0:
        precision = 0
    else:
        precision = tp / (tp + fp)
    #Recall
    if tp + fn == 0:
        recall = 0
    else:
        recall = tp / (tp + fn)
    #F1
    if precision + recall == 0:
        f1 = 0
    else:
        f1 = (2 * precision * recall) / (precision + recall)

    precisions.append(precision)
    recalls.append(recall)
    f1_scores.append(f1)

    accuracy = sum(predictions[k] == y[k] for k in range(len(y))) / len(y)



    return {'accuracy': accuracy, 'macro_precision': (sum(precisions) / num_classes), 'macro_recall': (sum(recalls) / num_classes),
            'macro f1_score': (sum(f1_scores) / num_classes)}

#### Evaluate first experiment ###
