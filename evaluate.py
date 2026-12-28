from Layers import predict, sigmoid
from Features import num_classes, X_dev, y_dev
from training import model

def predict_proba(model, X):
    return [sigmoid(row[0]) for row in model.forward(X)]

def predict(model, X):
    return [int(p > 0.5) for p in predict_proba(model, X)]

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
    predicted = predict(model, X)
    acc = accuracy(predicted, y)
    macro_p, macro_r = macro_precision_recall(predicted, y)

    return {'accuracy': acc, 'macro_precision': macro_p, 'macro_recall': macro_r}

#### Evaluate first experiment ####
results = evaluate(model, X_dev, y_dev)

