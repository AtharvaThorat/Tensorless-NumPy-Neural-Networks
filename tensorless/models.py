from __future__ import absolute_import, division, print_function

import numpy as np
from tensorless.layers import *


""" Super Class """


class Module(object):
    def __init__(self):
        self.params = {}
        self.grads = {}

    def forward(self, feat, is_training=True, seed=None):
        output = feat
        for layer in self.net.layers:
            # Some layers accept (x, is_training=..., seed=...) (e.g. dropout),
            # while many layers accept only (x). Try the extended signature first
            # and fall back to plain call if the layer doesn't accept those kwargs.
            try:
                output = layer.forward(output, is_training=is_training, seed=seed)
            except TypeError:
                # layer.forward doesn't accept is_training/seed params
                output = layer.forward(output)
        # gather params after building forward pass so Module.params is up-to-date
        if hasattr(self.net, "gather_params"):
            self.net.gather_params()
        return output

    def backward(self, dprev):
        for layer in self.net.layers[::-1]:
            dprev = layer.backward(dprev)
        if hasattr(self.net, "gather_grads"):
            self.net.gather_grads()
        return dprev


""" Classes """


class FCLeakyReLU(Module):
    def __init__(self, keep_prob=0, dtype=np.float32, seed=None):
        super().__init__()
        # Flatten -> Fully connected -> Leaky ReLU
        # Input (N, 5, 3) will be flattened to (N, 15) and mapped to output dim 5
        self.net = sequential(
            flatten(name="flat"),
            fc(15, 5, init_scale=1e-2, name="fc"),
            leaky_relu(name="leaky_relu"),
        )


class SmallFullyConnectedNetwork(Module):
    def __init__(self, keep_prob=0, dtype=np.float32, seed=None):
        super().__init__()
        """
        Small two-layer fully connected network used in gradient tests:
        FC(D -> H) -> LeakyReLU -> FC(H -> C)

        Dimensions are fixed (D=6, H=35, C=8, init std=0.02) for the gradient tests.
        We name layers 'fc1' and 'fc2' so parameter names are:
          - 'fc1_w', 'fc1_b'
          - 'fc2_w', 'fc2_b'
        """
        # Fixed dims for the gradient tests.
        self.net = sequential(
            fc(6, 35, init_scale=0.02, name="fc1"),
            leaky_relu(name="relu1"),
            fc(35, 8, init_scale=0.02, name="fc2"),
        )


class DropoutNet(Module):
    def __init__(self, keep_prob=0, dtype=np.float32, seed=None):
        super().__init__()
        self.dropout = dropout
        self.seed = seed
        self.net = sequential(
            flatten(name="flat"),
            fc(15, 20, 5e-2, name="fc1"),
            leaky_relu(name="relu1"),
            fc(20, 30, 5e-2, name="fc2"),
            leaky_relu(name="relu2"),
            fc(30, 10, 5e-2, name="fc3"),
            leaky_relu(name="relu3"),
            dropout(keep_prob, seed=seed),
        )


class TinyNet(Module):
    def __init__(self, keep_prob=0, dtype=np.float32, seed=None):
        super().__init__()
        """Two-layer MLP for quick training/sanity checks:
           Flatten -> FC(input_dim -> hidden_dim) -> LeakyReLU -> FC(hidden_dim -> num_classes)
        """
        input_dim = 32 * 32 * 3  # CIFAR-10 flattened size
        hidden_dim = 100         # reasonable default for a tiny net
        num_classes = 10         # CIFAR-10

        self.net = sequential(
            flatten(name="flat"),
            fc(input_dim, hidden_dim, 5e-2, name="fc1"),
            leaky_relu(name="relu1"),
            fc(hidden_dim, num_classes, 5e-2, name="fc2"),
        )


class DropoutNetTest(Module):
    def __init__(self, keep_prob=0, dtype=np.float32, seed=None):
        super().__init__()
        """3072-500-500-10 network with dropout after the first layer."""
        self.dropout = dropout
        self.seed = seed
        self.net = sequential(
            flatten(name="flat"),
            fc(3072, 500, 1e-2, name="fc1"),
            dropout(keep_prob, seed=seed),
            leaky_relu(name="relu1"),
            fc(500, 500, 1e-2, name="fc2"),
            leaky_relu(name="relu2"),
            fc(500, 10, 1e-2, name="fc3"),
        )


class FullyConnectedNetwork(Module):
    def __init__(self, keep_prob=0, dtype=np.float32, seed=None):
        super().__init__()
        """Five hidden layers of 100 units, used to compare optimizers on CIFAR-10."""
        self.net = sequential(
            flatten(name="flat"),
            fc(3072, 100, 5e-2, name="fc1"),
            leaky_relu(name="relu1"),
            fc(100, 100, 5e-2, name="fc2"),
            leaky_relu(name="relu2"),
            fc(100, 100, 5e-2, name="fc3"),
            leaky_relu(name="relu3"),
            fc(100, 100, 5e-2, name="fc4"),
            leaky_relu(name="relu4"),
            fc(100, 100, 5e-2, name="fc5"),
            leaky_relu(name="relu5"),
            fc(100, 10, 5e-2, name="fc6"),
        )
