from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import numpy as np


class sequential(object):
    def __init__(self, *args):
        """
        Container that chains layers and indexes their parameters by name.
        """
        self.params = {}
        self.grads = {}
        self.layers = []
        self.paramName2Indices = {}
        self.layer_names = {}

        # process the parameters layer by layer
        for layer_cnt, layer in enumerate(args):
            for n, v in layer.params.items():
                self.params[n] = v
                self.paramName2Indices[n] = layer_cnt
            for n, v in layer.grads.items():
                self.grads[n] = v
            if layer.name in self.layer_names:
                raise ValueError("Existing name {}!".format(layer.name))
            self.layer_names[layer.name] = True
            self.layers.append(layer)

    def assign(self, name, val):
        # load the given values to the layer by name
        layer_cnt = self.paramName2Indices[name]
        self.layers[layer_cnt].params[name] = val

    def assign_grads(self, name, val):
        # load the given values to the layer by name
        layer_cnt = self.paramName2Indices[name]
        self.layers[layer_cnt].grads[name] = val

    def get_params(self, name):
        # return the parameters by name
        return self.params[name]

    def get_grads(self, name):
        # return the gradients by name
        return self.grads[name]

    def gather_params(self):
        """
        Collect the parameters of every submodules
        """
        for layer in self.layers:
            for n, v in layer.params.items():
                self.params[n] = v

    def gather_grads(self):
        """
        Collect the gradients of every submodules
        """
        for layer in self.layers:
            for n, v in layer.grads.items():
                self.grads[n] = v

    def load(self, pretrained):
        """
        Load a pretrained model by names
        """
        for layer in self.layers:
            if not hasattr(layer, "params"):
                continue
            for n, v in layer.params.items():
                if n in pretrained.keys():
                    layer.params[n] = pretrained[n].copy()
                    print(
                        "Loading Params: {} Shape: {}".format(n, layer.params[n].shape)
                    )


class flatten(object):
    def __init__(self, name="flatten"):
        """
        - name: the name of current layer
        - meta: cached input for the backward pass
        """
        self.name = name
        self.params = {}
        self.grads = {}
        self.meta = None

    def forward(self, feat):
        output = None
        # feat can be (N, d1, d2, ..., dk). We want (N, D) where D = prod(d1..dk)
        feat = np.asarray(feat)
        if feat.ndim < 2:
            # if single vector, just keep as (N, 1)
            output = feat.reshape(feat.shape[0], -1)
        else:
            N = feat.shape[0]
            output = feat.reshape(N, -1)
        self.meta = feat
        return output

    def backward(self, dprev):
        feat = self.meta
        if feat is None:
            raise ValueError("No forward function called before for this module!")
        dfeat = None
        # dprev is (N, D) and we need to reshape back to feat.shape
        dprev = np.asarray(dprev)
        dfeat = dprev.reshape(feat.shape)
        self.meta = None
        return dfeat


class fc(object):
    def __init__(self, input_dim, output_dim, init_scale=0.002, name="fc"):
        """
        In forward pass, please use self.params for the weights and biases for this layer
        In backward pass, store the computed gradients to self.grads
        - name: the name of current layer
        - input_dim: input dimension
        - output_dim: output dimension
        - meta: to store the forward pass activations for computing backpropagation
        """
        self.name = name
        self.w_name = name + "_w"
        self.b_name = name + "_b"
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.params = {}
        self.grads = {}
        self.params[self.w_name] = init_scale * np.random.randn(input_dim, output_dim)
        self.params[self.b_name] = np.zeros(output_dim)
        self.grads[self.w_name] = None
        self.grads[self.b_name] = None
        self.meta = None

    def forward(self, feat):
        output = None
        assert (
            len(feat.shape) == 2 and feat.shape[-1] == self.input_dim
        ), "But got {} and {}".format(feat.shape, self.input_dim)
        W = self.params[self.w_name]  # shape (input_dim, output_dim)
        b = self.params[self.b_name]  # shape (output_dim,)
        # feat: (N, input_dim)
        output = feat.dot(W) + b.reshape(1, -1)
        self.meta = feat
        return output

    def backward(self, dprev):
        feat = self.meta
        if feat is None:
            raise ValueError("No forward function called before for this module!")
        dfeat, self.grads[self.w_name], self.grads[self.b_name] = None, None, None
        assert (
            len(feat.shape) == 2 and feat.shape[-1] == self.input_dim
        ), "But got {} and {}".format(feat.shape, self.input_dim)
        assert (
            len(dprev.shape) == 2 and dprev.shape[-1] == self.output_dim
        ), "But got {} and {}".format(dprev.shape, self.output_dim)
        # dprev: (N, output_dim)
        N = feat.shape[0]
        # gradient wrt weights: X^T * dprev
        dW = feat.T.dot(dprev)  # shape (input_dim, output_dim)
        # gradient wrt bias: sum over batch
        db = np.sum(dprev, axis=0)  # shape (output_dim,)
        # gradient wrt input:
        dfeat = dprev.dot(self.params[self.w_name].T)  # shape (N, input_dim)

        # store grads
        self.grads[self.w_name] = dW
        self.grads[self.b_name] = db
        self.meta = None
        return dfeat


class leaky_relu(object):
    def __init__(self, negative_slope=0.01, name="leaky_relu"):
        """
        - negative_slope: value that negative inputs are multiplied by
        - name: the name of current layer
        - meta: to store the forward pass activations for computing backpropagation
        """
        self.negative_slope = negative_slope
        self.name = name
        self.params = {}
        self.grads = {}
        self.meta = None

    def forward(self, feat):
        """LeakyReLU(x) = x if x >= 0 else negative_slope * x"""
        output = None
        feat = np.asarray(feat)
        output = np.where(feat >= 0, feat, self.negative_slope * feat)
        self.meta = feat
        return output

    def backward(self, dprev):
        """Gradient is 1 on the positive side and negative_slope on the negative side."""
        feat = self.meta
        if feat is None:
            raise ValueError("No forward function called before for this module!")
        dfeat = None
        slope = self.negative_slope
        grad_mask = np.where(feat >= 0, 1.0, slope)
        dfeat = dprev * grad_mask
        self.meta = None
        return dfeat


class dropout(object):
    def __init__(self, keep_prob, seed=None, name="dropout"):
        """
        - name: the name of current layer
        - keep_prob: probability that each element is kept.
        - meta: to store the forward pass activations for computing backpropagation
        - kept: the mask for dropping out the neurons
        - is_training: dropout behaves differently during training and testing, use
                       this to indicate which phase is the current one
        - rng: numpy random number generator using the given seed
        """
        self.name = name
        self.params = {}
        self.grads = {}
        self.keep_prob = keep_prob
        self.meta = None
        self.kept = None
        self.is_training = False
        self.rng = np.random.RandomState(seed)
        assert (
            keep_prob >= 0 and keep_prob <= 1
        ), "Keep Prob = {} is not within [0, 1]".format(keep_prob)

    def forward(self, feat, is_training=True, seed=None):
        if seed is not None:
            self.rng = np.random.RandomState(seed)
        kept = None
        output = None
        x = np.asarray(feat)
        # If keep_prob == 0, treat as no dropout
        if (self.keep_prob == 0) or (self.keep_prob == 1):
            # no dropout (either disabled or keep everything)
            kept = np.ones_like(x, dtype=np.float32)
            output = x.copy()
        else:
            if is_training:
                # generate mask with probability keep_prob
                mask = (self.rng.rand(*x.shape) < self.keep_prob).astype(np.float32)
                # scale to maintain expectation (inverted dropout)
                output = x * mask / (self.keep_prob)
                kept = mask
            else:
                # at test time, do nothing (since we used inverted dropout during training)
                kept = np.ones_like(x, dtype=np.float32)
                output = x.copy()
        self.kept = kept
        self.is_training = is_training
        self.meta = feat
        return output

    def backward(self, dprev):
        feat = self.meta
        dfeat = None
        if feat is None:
            raise ValueError("No forward function called before for this module!")
        if (self.keep_prob == 0) or (self.keep_prob == 1):
            # no dropout applied during forward -> gradient flows unchanged
            dfeat = dprev.copy()
        else:
            if self.is_training:
                # mask was applied and scaled during forward
                dfeat = dprev * (self.kept / self.keep_prob)
            else:
                # during test, kept was ones and no scaling applied, gradient flows unchanged
                dfeat = dprev.copy()
        self.is_training = False
        self.meta = None
        return dfeat


class cross_entropy(object):
    def __init__(self, size_average=True):
        """
        - size_average: if dividing by the batch size or not
        - logit: intermediate variables to store the scores
        - label: Ground truth label for classification task
        """
        self.size_average = size_average
        self.logit = None
        self.label = None

    def forward(self, feat, label):
        logit = softmax(feat)
        loss = None
        probs = np.asarray(logit)
        labels = np.asarray(label).astype(np.int64)
        N = probs.shape[0]
        # numerical stability: softmax already handled it
        # negative log likelihood
        correct_logprobs = -np.log(probs[np.arange(N), labels] + 1e-12)
        if self.size_average:
            loss = np.mean(correct_logprobs)
        else:
            loss = np.sum(correct_logprobs)
        self.logit = logit
        self.label = label
        return loss

    def backward(self):
        logit = self.logit
        label = self.label
        if logit is None:
            raise ValueError("No forward function called before for this module!")
        dlogit = None
        probs = np.asarray(logit).copy()
        labels = np.asarray(label).astype(np.int64)
        N = probs.shape[0]
        dlogit = probs
        dlogit[np.arange(N), labels] -= 1.0
        if self.size_average:
            dlogit /= float(N)
        # if not size_average, keep sum form (no division)
        self.logit = None
        self.label = None
        return dlogit


def softmax(feat):
    scores = None
    x = np.asarray(feat)
    # Shift for numerical stability
    x_shift = x - np.max(x, axis=-1, keepdims=True)
    exp_x = np.exp(x_shift)
    denom = np.sum(exp_x, axis=-1, keepdims=True)
    scores = exp_x / (denom + 1e-12)
    return scores
