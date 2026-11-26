from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import numpy as np


""" Super Class """


class Optimizer(object):
    """
    Base class: subclasses implement update(layer) for one layer.
    """

    def __init__(self, net, lr=1e-4):
        self.net = net  # the model
        self.lr = lr  # learning rate

    """ Make a step and update all parameters """

    def step(self):
        #### FOR RNN / LSTM ####
        if hasattr(self.net, "preprocess") and self.net.preprocess is not None:
            self.update(self.net.preprocess)
        if hasattr(self.net, "rnn") and self.net.rnn is not None:
            self.update(self.net.rnn)
        if hasattr(self.net, "postprocess") and self.net.postprocess is not None:
            self.update(self.net.postprocess)

        #### MLP ####
        if (
            not hasattr(self.net, "preprocess")
            and not hasattr(self.net, "rnn")
            and not hasattr(self.net, "postprocess")
        ):
            for layer in self.net.layers:
                self.update(layer)


""" Classes """


class SGD(Optimizer):
    """Vanilla SGD"""

    def __init__(self, net, lr=1e-4):
        self.net = net
        self.lr = lr

    def update(self, layer):
        for n, dv in layer.grads.items():
            layer.params[n] -= self.lr * dv


class SGDM(Optimizer):
    """SGD with Momentum"""

    def __init__(self, net, lr=1e-4, momentum=0.0):
        self.net = net
        self.lr = lr
        self.momentum = momentum
        # velocity should map parameter name -> numpy array
        self.velocity = {}  # last update of the velocity

    def update(self, layer):
        # v_t = gamma * v_{t-1} - lr * grad
        # param += v_t
        for name, grad in layer.grads.items():
            # previous velocity (0 if not present)
            v_prev = self.velocity.get(name)
            if v_prev is None:
                v_prev = np.zeros_like(grad)
            # new velocity
            v_new = self.momentum * v_prev - self.lr * grad
            # update parameter
            layer.params[name] += v_new
            # store velocity
            self.velocity[name] = v_new


class RMSProp(Optimizer):
    """RMSProp optimizer"""

    def __init__(self, net, lr=1e-2, decay=0.99, eps=1e-8):
        self.net = net
        self.lr = lr
        self.decay = decay
        self.eps = eps
        # cache maps parameter name -> running average of squared grads
        self.cache = {}

    def update(self, layer):
        # cache = decay * cache + (1 - decay) * grad^2
        # param -= lr * grad / (sqrt(cache) + eps)
        for name, grad in layer.grads.items():
            cache_prev = self.cache.get(name)
            if cache_prev is None:
                cache_prev = np.zeros_like(grad)
            cache_new = self.decay * cache_prev + (1.0 - self.decay) * (grad ** 2)
            # parameter update
            layer.params[name] -= self.lr * grad / (np.sqrt(cache_new) + self.eps)
            # store updated cache
            self.cache[name] = cache_new


class Adam(Optimizer):
    """Adam optimizer with higher-precision intermediates and float64 moments"""

    def __init__(self, net, lr=1e-3, beta1=0.9, beta2=0.999, t=0, eps=1e-8):
        self.net = net
        self.lr = lr
        self.beta1, self.beta2 = beta1, beta2
        self.eps = eps
        self.mt = {}  # first moment estimates (we will keep as float64)
        self.vt = {}  # second moment estimates (we will keep as float64)
        self.t = t  # time step

    def update(self, layer):
        # minimize repeated downcasting rounding error.
        # m_t = beta1 * m_{t-1} + (1 - beta1) * grad
        # v_t = beta2 * v_{t-1} + (1 - beta2) * grad^2
        # m_hat = m_t / (1 - beta1^t)
        # v_hat = v_t / (1 - beta2^t)
        # param -= lr * m_hat / (sqrt(v_hat) + eps)
        # Increment timestep (we increment once per update() call)
        self.t += 1

        for name, grad in layer.grads.items():
            # retrieve previous moments, initialize if needed (as float64)
            m_prev = self.mt.get(name)
            v_prev = self.vt.get(name)
            if m_prev is None:
                m_prev = np.zeros_like(grad, dtype=np.float64)
            if v_prev is None:
                v_prev = np.zeros_like(grad, dtype=np.float64)

            # promote grad to float64 for stable intermediate arithmetic
            grad64 = grad.astype(np.float64, copy=False)

            # update biased first/second moment estimates in float64
            m_t64 = self.beta1 * m_prev + (1.0 - self.beta1) * grad64
            v_t64 = self.beta2 * v_prev + (1.0 - self.beta2) * (grad64 ** 2)

            # bias-corrected estimates (float64)
            bias_correction1 = 1.0 - (self.beta1 ** self.t)
            bias_correction2 = 1.0 - (self.beta2 ** self.t)
            # guard against exact-zero denominator (very unlikely) by adding tiny epsilon in denom
            m_hat = m_t64 / (bias_correction1 + 1e-30)
            v_hat = v_t64 / (bias_correction2 + 1e-30)

            # parameter update (float64)
            update64 = self.lr * m_hat / (np.sqrt(v_hat) + self.eps)

            # apply update to parameter in float64 then cast back to native dtype
            param_native = layer.params[name]
            layer.params[name] = (param_native.astype(np.float64, copy=False) - update64).astype(
                param_native.dtype
            )

            # store back the m_t and v_t AS float64 (do NOT cast down)
            self.mt[name] = m_t64
            self.vt[name] = v_t64
