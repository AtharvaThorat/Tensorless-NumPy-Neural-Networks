from __future__ import absolute_import, division, print_function

from tensorless.layers import *
from tensorless.optim import *
import numpy as np
import math


class DataLoader(object):
    """
    Data loader class.

    Arguments:
    - data: Array of input data, of shape (batch_size, d_1, ..., d_k)
    - labels: Array of labels, of shape (batch_size,)
    - batch_size: The size of each returned minibatch
    """

    def __init__(self, data, labels, batch_size):
        self.data = data
        self.labels = labels
        self.batch_size = batch_size
        self.indices = np.asarray(range(data.shape[0]))
        # Shuffle initially so first epoch isn't deterministic ordering
        self._shuffle()

    # reset the indices to be full length
    def _reset(self):
        self.indices = np.asarray(range(self.data.shape[0]))

    # Call this shuffle function after the last batch for each epoch
    def _shuffle(self):
        np.random.shuffle(self.indices)

    # Get the next batch of data
    def get_batch(self):
        # If not enough indices left for a full batch, reset and shuffle
        if len(self.indices) < self.batch_size:
            self._reset()
            self._shuffle()
        indices_curr = self.indices[0 : self.batch_size]
        data_batch = self.data[indices_curr]
        labels_batch = self.labels[indices_curr]
        # remove the indices we just used
        self.indices = np.delete(self.indices, range(self.batch_size))
        return data_batch, labels_batch


def compute_acc(model, data, labels, num_samples=None, batch_size=100):
    """
    Compute the accuracy of given data and labels
    """
    N = data.shape[0]
    if num_samples is not None and N > num_samples:
        indices = np.random.choice(N, num_samples, replace=False)
        N = num_samples
        data = data[indices]
        labels = labels[indices]

    num_batches = N // batch_size
    if N % batch_size != 0:
        num_batches += 1
    preds = []
    for i in range(num_batches):
        start = i * batch_size
        end = (i + 1) * batch_size
        # call with explicit named argument for clarity
        output = model.forward(data[start:end], is_training=False)
        scores = softmax(output)
        pred = np.argmax(scores, axis=1)
        preds.append(pred)
    preds = np.hstack(preds)
    accuracy = np.mean(preds == labels)
    return accuracy


def train_net(
    data,
    model,
    loss_func,
    optimizer,
    batch_size,
    max_epochs,
    lr_decay=1.0,
    lr_decay_every=1000,
    show_every=10,
    verbose=False,
):
    """
    Mini-batch training loop with step learning-rate decay.
    Keeps the parameters from the epoch with the best validation accuracy.

    Returns (best_params, loss_history, train_acc_history, val_acc_history).
    """

    # Initialize the variables
    data_train, labels_train = data["data_train"]
    data_val, labels_val = data["data_val"]
    dataloader = DataLoader(data_train, labels_train, batch_size)
    opt_val_acc = 0.0
    opt_params = None
    loss_hist = []
    train_acc_hist = []
    val_acc_hist = []

    # Compute the maximum iterations and iterations per epoch
    # Use ceil to include the last partial batch as an iteration of the epoch
    iters_per_epoch = int(math.ceil(data_train.shape[0] / batch_size))
    max_iters = int(iters_per_epoch * max_epochs)

    # Start the training
    for epoch in range(max_epochs):
        # Compute the starting iteration and ending iteration for current epoch
        iter_start = epoch * iters_per_epoch
        iter_end = (epoch + 1) * iters_per_epoch

        # Decay the learning rate every specified epochs
        if epoch % lr_decay_every == 0 and epoch > 0:
            optimizer.lr = optimizer.lr * lr_decay
            print("Decaying learning rate of the optimizer to {}".format(optimizer.lr))

        # Main training loop
        for it in range(iter_start, iter_end):
            data_batch, labels_batch = dataloader.get_batch()

            # Forward
            scores = model.forward(data_batch, is_training=True, seed=None)
            loss = loss_func.forward(scores, labels_batch)

            # Backward
            dloss = loss_func.backward()
            model.backward(dloss)

            # Update parameters
            optimizer.step()

            # record loss
            loss_hist.append(loss)

            # Show the training loss
            if verbose and it % show_every == 0:
                try:
                    print("(Iteration {} / {}) loss: {}".format(it + 1, max_iters, loss))
                except NameError:
                    print("(Iteration {} / {}) loss: <no loss available yet>".format(it + 1, max_iters))

        # End of epoch, compute the accuracies
        train_acc = compute_acc(model, data_train, labels_train, num_samples=None, batch_size=batch_size)
        val_acc = compute_acc(model, data_val, labels_val, num_samples=None, batch_size=batch_size)
        train_acc_hist.append(train_acc)
        val_acc_hist.append(val_acc)

        # Save the best params for the model
        if val_acc > opt_val_acc:
            # gather_params may populate model.net.params; copy to store best
            model.net.gather_params()
            opt_params = {k: v.copy() for k, v in model.net.params.items()}
            opt_val_acc = val_acc

        # Show the training accuracies
        if verbose:
            print(
                "(Epoch {} / {}) Training Accuracy: {}, Validation Accuracy: {}".format(
                    epoch + 1, max_epochs, train_acc, val_acc
                )
            )

    # Ensure some params are returned even if no improvement happened
    if opt_params is None:
        model.net.gather_params()
        opt_params = {k: v.copy() for k, v in model.net.params.items()}

    return opt_params, loss_hist, train_acc_hist, val_acc_hist
