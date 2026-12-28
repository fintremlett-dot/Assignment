import Layers
import Features
import random
import training
import evaluate

#### Experimentation #####
hidden_sizes = [None, 16, 32, 64, 128]
experiments = []
for size in hidden_sizes:
    random.seed(1)
    if size is None:
        model = Layers.Sequential([Layers.SparseLinear(len(Features.enc), Features.num_classes)])
    else:
        model = Layers.make_network(len(Features.enc), size, Features.num_classes)

    training.small_start(model)

    train_history, dev_history = training.train(
        model, Features.X_train, Features.y_train, Features.X_dev, Features.y_dev, lr = 0.01, n_epochs = 20, batch_size = 128
    )

    accuracy, precision, recall, f1 = evaluate.evaluate(model, Features.X_dev, Features.y_dev)

    experiments.append({'hidden_size': size,
                        'model': model,
                        'train_history': train_history,
                        'dev_history': dev_history,
                        'accuracy': accuracy,
                        'precision': precision,
                        'recall': recall,
                        'f1': f1})

for experiment in experiments:
    print('Hidden size', experiment['hidden_size'])
    print('Accuracy', round(experiment['accuracy'], 3))
    print('Precision', round(experiment['precision'], 3))
    print('Recall', round(experiment['recall'], 3))
    print('F1', round(experiment['f1'], 3))
