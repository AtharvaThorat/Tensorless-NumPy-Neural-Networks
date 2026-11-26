"""tensorless: a small neural-network library written in pure NumPy."""

from tensorless.layers import sequential, flatten, fc, leaky_relu, dropout, cross_entropy, softmax
from tensorless.optim import SGD, SGDM, RMSProp, Adam
from tensorless.trainer import DataLoader, train_net, compute_acc
from tensorless.models import TinyNet, FullyConnectedNetwork

__all__ = [
    "sequential", "flatten", "fc", "leaky_relu", "dropout", "cross_entropy", "softmax",
    "SGD", "SGDM", "RMSProp", "Adam",
    "DataLoader", "train_net", "compute_acc",
    "TinyNet", "FullyConnectedNetwork",
]
