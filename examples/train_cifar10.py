"""Train the two-layer TinyNet on CIFAR-10 with plain SGD.

Uses the same data split and hyperparameters as the walkthrough notebook:
batch 128, lr 1e-2, decay x0.95 every 5 epochs, 40 epochs.

    python examples/train_cifar10.py              # full run
    python examples/train_cifar10.py --epochs 5   # quick check
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from tensorless import SGD, TinyNet, compute_acc, cross_entropy, train_net  # noqa: E402


def load_cifar10(root="data"):
    """Returns float32 images in [0, 1] and int64 labels.

    The 10k official test set is split 80/20 into validation and test.
    torchvision is used only to download and unpack the archive.
    """
    from sklearn.model_selection import train_test_split
    from torchvision.datasets import CIFAR10

    download = not os.path.isdir(os.path.join(root, "cifar-10-batches-py"))
    train = CIFAR10(root=root, download=download, train=True)
    test = CIFAR10(root=root, train=False)

    def to_arrays(dset):
        return np.divide(dset.data, 255, dtype=np.float32), np.array(dset.targets, dtype=np.int64)

    x_train, y_train = to_arrays(train)
    x_rest, y_rest = to_arrays(test)
    x_val, x_test, y_val, y_test = train_test_split(x_rest, y_rest, test_size=0.2)
    return {
        "data_train": (x_train, y_train),
        "data_val": (x_val, y_val),
        "data_test": (x_test, y_test),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--save", default="tinynet_params.npz", help="where to store the best weights")
    args = parser.parse_args()

    data = load_cifar10()
    model = TinyNet()
    optimizer = SGD(model.net, args.lr)

    best_params, loss_hist, train_acc, val_acc = train_net(
        data, model, cross_entropy(), optimizer,
        batch_size=args.batch_size, max_epochs=args.epochs,
        lr_decay=0.95, lr_decay_every=5, show_every=10000, verbose=True,
    )

    model.net.load(best_params)
    x_test, y_test = data["data_test"]
    print("Best validation accuracy: {:.2%}".format(max(val_acc)))
    print("Test accuracy:            {:.2%}".format(compute_acc(model, x_test, y_test)))
    np.savez(args.save, **best_params)
    print("Saved weights to", args.save)


if __name__ == "__main__":
    main()
