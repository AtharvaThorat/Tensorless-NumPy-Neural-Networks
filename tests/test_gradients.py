"""Numerical gradient checks for every layer, the loss, and full networks.

Each analytic backward pass is compared against a centered finite-difference
estimate; the relative-error thresholds match the ones used in the notebook.
"""
import numpy as np
import pytest

from tensorless.grad_check import eval_numerical_gradient, eval_numerical_gradient_array, rel_error
from tensorless.layers import cross_entropy, dropout, fc, flatten, leaky_relu, softmax
from tensorless.models import DropoutNet, SmallFullyConnectedNetwork, FCLeakyReLU


@pytest.fixture(autouse=True)
def _seed():
    np.random.seed(0)


def test_fc_backward():
    inp = np.random.randn(15, 2, 2, 3)
    w, b, dout = np.random.randn(12, 15), np.random.randn(15), np.random.randn(15, 15)
    flat = flatten(name="flat")
    x = flat.forward(inp)
    layer = fc(12, 15, name="fc")
    layer.params[layer.w_name], layer.params[layer.b_name] = w, b

    dx_num = eval_numerical_gradient_array(lambda x: layer.forward(x), x, dout)
    dw_num = eval_numerical_gradient_array(lambda w: layer.forward(x), w, dout)
    db_num = eval_numerical_gradient_array(lambda b: layer.forward(x), b, dout)
    layer.forward(x)
    dx = layer.backward(dout)

    assert rel_error(dx_num, dx) < 1e-7
    assert rel_error(dw_num, layer.grads[layer.w_name]) < 1e-7
    assert rel_error(db_num, layer.grads[layer.b_name]) < 1e-7
    assert flat.backward(dx).shape == inp.shape


def test_leaky_relu_backward():
    x, dout = np.random.randn(15, 15), np.random.randn(15, 15)
    act = leaky_relu(negative_slope=0.01)
    dx_num = eval_numerical_gradient_array(lambda x: act.forward(x), x, dout)
    act.forward(x)
    assert rel_error(dx_num, act.backward(dout)) < 1e-10


def test_dropout_backward_and_scaling():
    x = np.random.randn(5, 5) + 5
    dout = np.random.randn(*x.shape)
    layer = dropout(0.5, seed=100)
    layer.forward(x, True, seed=1)
    dx = layer.backward(dout)
    dx_num = eval_numerical_gradient_array(lambda xx: layer.forward(xx, True, seed=1), x, dout)
    assert rel_error(dx, dx_num) < 1e-10

    # inverted dropout keeps the expected activation unchanged
    big = np.random.randn(500, 500) + 5.0
    out = dropout(0.25).forward(big, True)
    assert abs(out.mean() - big.mean()) < 0.05
    assert np.allclose(dropout(0.25).forward(big, False), big)


def test_softmax_cross_entropy():
    x = 0.001 * np.random.randn(100, 8)
    y = np.random.randint(8, size=100)
    loss_fn = cross_entropy()
    dx_num = eval_numerical_gradient(lambda x: loss_fn.forward(x, y), x, verbose=False)
    loss = loss_fn.forward(x, y)
    assert abs(loss - np.log(8)) < 1e-2  # near-uniform scores -> loss ~ ln(C)
    assert rel_error(dx_num, loss_fn.backward()) < 1e-7
    assert np.allclose(softmax(np.random.randn(4, 6)).sum(axis=1), 1.0)


@pytest.mark.parametrize("model_cls, x_shape, n_classes", [
    (FCLeakyReLU, (3, 5, 3), None),
    (SmallFullyConnectedNetwork, (5, 6), 8),
])
def test_network_gradients(model_cls, x_shape, n_classes):
    model = model_cls()
    x = np.random.randn(*x_shape)
    if n_classes is None:
        dout = np.random.randn(x_shape[0], 5)
        out = model.forward(x)
        model.backward(dout)
        for name in ("fc_w", "fc_b"):
            f = lambda _: model.forward(x)
            num = eval_numerical_gradient_array(f, model.net.get_params(name), dout)
            assert rel_error(num, model.net.get_grads(name)) < 1e-7
        return
    y = np.random.randint(n_classes, size=x_shape[0])
    loss_fn = cross_entropy()
    loss_fn.forward(model.forward(x), y)
    model.backward(loss_fn.backward())
    for name in sorted(model.net.params):
        f = lambda _: loss_fn.forward(model.forward(x), y)
        num = eval_numerical_gradient(f, model.net.params[name], verbose=False, h=1e-5)
        assert rel_error(num, model.net.grads[name]) < 1e-6, name


@pytest.mark.parametrize("keep_prob", [0, 0.25, 0.5])
def test_dropout_network_gradients(keep_prob):
    seed = 4321
    np.random.seed(seed)
    X, y = np.random.randn(3, 15), np.random.randint(10, size=3)
    model = DropoutNet(keep_prob=keep_prob, seed=seed)
    loss_fn = cross_entropy()
    loss_fn.forward(model.forward(X, True, seed=seed), y)
    model.backward(loss_fn.backward())
    for name in sorted(model.net.params):
        f = lambda _: loss_fn.forward(model.forward(X, True, seed=seed), y)
        num = eval_numerical_gradient(f, model.net.params[name], verbose=False, h=1e-5)
        # entries near 1e-8 make the relative error noisy, so also bound the absolute gap
        assert rel_error(num, model.net.grads[name]) < 1e-2, name
        assert np.max(np.abs(num - model.net.grads[name])) < 1e-8, name
