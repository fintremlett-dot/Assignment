from Layers import predict

def evaluate(model, X, y):
    predicted = predict(model, X)
    correct = 0
    tp = 0
    fp = 0
    fn = 0
    for k in range(len(y)):
        if predicted[k] == y[k]:
            correct += 1
        if predicted[k] == 1 and y[k] == 1:
            tp += 1
        if predicted[k] == 1 and y[k] == 0:
            fp += 1
        if predicted[k] == 0 and y[k] == 1:
            fn += 1
    p = tp / (tp + fp)
    r = tp + (tp + fn)
    return {'accuracy': correct / len(y), 'precision': p, 'recall': r, 'f_score': (2 * p * r) / (p+r)}



