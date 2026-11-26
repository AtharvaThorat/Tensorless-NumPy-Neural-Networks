"""Each optimizer's single step is checked against its update rule written out by hand."""
import numpy as np

from tensorless.layers import fc, sequential
from tensorless.optim import SGD, SGDM, Adam, RMSProp


def _layer(name):
    net = sequential(fc(4, 5, name=name))
    w = np.linspace(-0.4, 0.6, num=20).reshape(4, 5)
    dw = np.linspace(-0.6, 0.4, num=20).reshape(4, 5)
    key = name + "_w"
    net.layers[0].params = {key: w.copy()}
    net.layers[0].grads = {key: dw}
    return net, key, w, dw


def test_sgd():
    net, k, w, dw = _layer("sgd")
    SGD(net, 1e-2).step()
    assert np.allclose(net.layers[0].params[k], w - 1e-2 * dw)


def test_sgd_momentum():
    net, k, w, dw = _layer("sgdm")
    v0 = np.linspace(0.6, 0.9, num=20).reshape(4, 5)
    opt = SGDM(net, 1e-3, 0.9)
    opt.velocity = {k: v0}
    opt.step()
    v = 0.9 * v0 - 1e-3 * dw
    assert np.allclose(opt.velocity[k], v)
    assert np.allclose(net.layers[0].params[k], w + v)


def test_rmsprop():
    net, k, w, dw = _layer("rms")
    c0 = np.linspace(0.6, 0.9, num=20).reshape(4, 5)
    opt = RMSProp(net, 1e-2, 0.99)
    opt.cache = {k: c0}
    opt.step()
    c = 0.99 * c0 + 0.01 * dw**2
    assert np.allclose(opt.cache[k], c)
    assert np.allclose(net.layers[0].params[k], w - 1e-2 * dw / (np.sqrt(c) + 1e-8))


def test_adam_bias_correction():
    net, k, w, dw = _layer("adam")
    m0 = np.linspace(0.6, 0.9, num=20).reshape(4, 5)
    v0 = np.linspace(0.7, 0.5, num=20).reshape(4, 5)
    opt = Adam(net, 1e-2, 0.9, 0.999, t=5)
    opt.mt, opt.vt = {k: m0}, {k: v0}
    opt.step()
    m = 0.9 * m0 + 0.1 * dw
    v = 0.999 * v0 + 0.001 * dw**2
    m_hat, v_hat = m / (1 - 0.9**6), v / (1 - 0.999**6)
    assert np.allclose(net.layers[0].params[k], w - 1e-2 * m_hat / (np.sqrt(v_hat) + 1e-8), atol=1e-7)
