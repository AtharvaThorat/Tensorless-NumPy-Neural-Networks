<p align="center">
  <img src="assets/banner.svg" alt="tensorless: neural networks from first principles in pure NumPy" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white">
  <img src="https://img.shields.io/badge/NumPy-only-013243?logo=numpy&logoColor=white">
  <img src="https://img.shields.io/badge/autograd-none-e76624">
  <img src="https://img.shields.io/badge/tests-13%20passing-00a888">
  <img src="https://img.shields.io/badge/dataset-CIFAR--10-338ced">
</p>

<p align="center">
  <a href="#why-build-this">Why</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#whats-inside">What's inside</a> ·
  <a href="#results">Results</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#repository-structure">Structure</a> ·
  <a href="#limitations">Limitations</a>
</p>

# tensorless

> A small deep learning library written in pure NumPy. Every forward pass, every backward pass and every optimizer update is derived and coded by hand, then verified against numerical gradients before it touches real data.

`loss.backward()` hides a lot. This project opens it up: fully connected layers, Leaky ReLU, inverted dropout, a numerically stable softmax cross-entropy, a `sequential` container, a training loop, and four optimizers (SGD, SGD with momentum, RMSProp, Adam). With those pieces, a five-layer MLP reaches **51.1% validation accuracy on CIFAR-10**, and you can trace every number back to a line of NumPy.

---

## Why build this

Frameworks are great until something goes wrong. A loss that won't move, an exploding gradient or a dropout bug are much easier to diagnose when you have written the chain rule out yourself. This project was about building that intuition properly:

- **Backprop by hand.** Each layer owns its local gradient. The network composes them in reverse order.
- **Trust, but verify.** Analytic gradients are compared with centered finite differences. Nothing gets trained until the relative error is below 1e-7 for single layers (1e-3 for the dropout network, as noted below).
- **Optimizers as math.** Momentum, adaptive learning rates and Adam's bias correction are written directly from their update rules, then compared on identical networks with identical seeds.

## Architecture

<p align="center">
  <img src="assets/architecture.svg" alt="Layer chain with forward and backward flow, and the sequential container, optimizer and training loop" width="100%">
</p>

The design is deliberately simple. Every layer has the same contract:

```python
out = layer.forward(x)      # caches what it needs in layer.meta
dx  = layer.backward(dout)  # returns dL/dx and writes dL/dparams into layer.grads
```

`sequential` chains layers and indexes their parameters by name (`fc1_w`, `fc1_b`, ...), which makes checkpointing a dictionary copy. Optimizers never touch the math of a layer. They walk `net.layers`, read `layer.grads`, and update `layer.params` in place.

### Key design decisions

| Decision | Why |
|---|---|
| Layers cache their own inputs (`self.meta`) and clear the cache after backward | Keeps the backward pass stateless from the caller's side, and calling `backward` before `forward` raises an error instead of silently reusing old activations |
| Parameters addressed by name, not by position | `train_net` can snapshot the best epoch with `{k: v.copy()}` and `net.load(params)` restores it into a fresh model |
| **Inverted** dropout (scale by `1/keep_prob` at train time) | Inference needs no rescaling. The test-time forward pass is the identity |
| Softmax subtracts the row max before `exp` | Avoids overflow on large logits without changing the result |
| Cross-entropy gradient computed as `softmax(x) - one_hot(y)` | The fused form is cheaper and more stable than chaining softmax and log gradients separately |
| Adam keeps its moment estimates in **float64** | Repeatedly casting `m_t` and `v_t` back to float32 accumulates rounding error. The parameter is cast back only after the update |

## What's inside

**Layers** (`tensorless/layers.py`)

| Layer | Forward | Backward |
|---|---|---|
| `flatten` | `(N, d1..dk) → (N, D)` | reshape back to the cached input shape |
| `fc` | `x @ W + b` | `dW = xᵀ·dout`, `db = Σ dout`, `dx = dout·Wᵀ` |
| `leaky_relu` | `x if x ≥ 0 else αx` | `dout · (1 if x ≥ 0 else α)` |
| `dropout` | Bernoulli mask with `p = keep_prob`, scaled by `1/p` (train only) | same mask and scale. Identity at test time |
| `cross_entropy` | mean (or sum) negative log-likelihood of `softmax(x)` | `(softmax(x) − one_hot(y)) / N` |

**Optimizers** (`tensorless/optim.py`)

| Optimizer | Update rule |
|---|---|
| `SGD` | θ ← θ − η∇θ |
| `SGDM` | v ← γv − η∇θ; θ ← θ + v |
| `RMSProp` | E[g²] ← ρE[g²] + (1−ρ)g²; θ ← θ − ηg / (√E[g²] + ε) |
| `Adam` | first and second moments with bias correction m̂ = m/(1−β₁ᵗ), v̂ = v/(1−β₂ᵗ) |

**Training** (`tensorless/trainer.py`): a shuffling `DataLoader`, step learning-rate decay, per-epoch train and validation accuracy, and best-validation checkpointing.

**Gradient checking** (`tensorless/grad_check.py`): centered finite differences for scalar losses and for array-valued outputs with an upstream gradient.

## Results

### Every gradient checks out

Relative error between the analytic and numerical gradients, taken from the notebook run:

| Component | Max relative error |
|---|---|
| `fc` backward (dx / dW / db) | 2.0e-9 / 1.8e-10 / 1.6e-10 |
| `leaky_relu` backward | 5.7e-12 |
| `dropout` backward | 1.9e-11 |
| softmax + cross-entropy | 1.3e-8 |
| 2-layer network, all parameters | ≤ 1.7e-8 |
| 3-layer network with dropout (`keep_prob` ∈ {0, 0.25, 0.5}) | ≤ 7.4e-4 |
| SGD + Momentum / RMSProp / Adam single step | 8.9e-9 / 9.5e-8 / 1.1e-7 |

The same checks run as a `pytest` suite (13 tests), so a change that breaks a derivative fails CI-style instead of failing quietly during training.

### Optimizer shoot-out on CIFAR-10

Five hidden layers of 100 units each, Leaky ReLU, batch size 32, 15 epochs, same seed and same initial weights for every run.

<p align="center">
  <img src="assets/optimizer_comparison.png" alt="Validation accuracy and training loss for SGD, SGD with momentum, RMSProp and Adam" width="100%">
</p>

| Optimizer | Learning rate | Val. accuracy after epoch 1 | Best val. accuracy |
|---|---|---|---|
| SGD | 1e-2 | 12.6% | 45.8% |
| SGD + Momentum (γ = 0.9) | 1e-2 | 32.1% | 50.5% |
| RMSProp | 5e-4 | **36.1%** | **51.1%** |
| Adam | 5e-4 | 34.4% | 50.4% |

**What stands out:**

- **The first epoch tells the story.** Plain SGD spends its first ~2,000 iterations stuck near ln(10) ≈ 2.30, the loss of a uniform guess, and ends epoch 1 at 12.6%. Every other optimizer is already above 32% by then.
- **Momentum closes most of the gap on its own.** Adding γ = 0.9 to the same learning rate lifts the final accuracy by about 5 points.
- **Adaptive methods converge fastest.** RMSProp and Adam lead early and finish on top. Their best results sit within 1 point of momentum, which says more about the ceiling of an MLP on raw pixels than about the optimizers themselves.

### A two-layer net with plain SGD

`Flatten → FC(3072→100) → Leaky ReLU → FC(100→10)`, batch 128, learning rate 1e-2 decayed by 0.95 every 5 epochs, 40 epochs.

<p align="center">
  <img src="assets/tinynet_training.png" alt="Train and validation accuracy of TinyNet over 40 epochs" width="80%">
</p>

| Split | Accuracy |
|---|---|
| Validation (8,000 images) | 48.06% |
| **Test (2,000 held-out images)** | **47.75%** |

Train and validation stay close for about 20 epochs, then a small generalization gap of about 2.4 points opens up by epoch 40.

## Quickstart

```bash
git clone https://github.com/AtharvaThorat/Tensorless-NumPy-Neural-Networks.git
cd Tensorless-NumPy-Neural-Networks
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

**Run the gradient tests** (no dataset needed, about 2 seconds):

```bash
pytest -q
```

**Train on CIFAR-10** (downloads about 170 MB into `data/` on the first run):

```bash
python examples/train_cifar10.py              # 40 epochs, same setup as above
python examples/train_cifar10.py --epochs 5   # quick check
```

**Use it as a library:**

```python
import numpy as np
from tensorless import sequential, flatten, fc, leaky_relu, dropout, cross_entropy, Adam

class MLP:
    def __init__(self):
        self.net = sequential(
            flatten(name="flat"),
            fc(3072, 256, init_scale=5e-2, name="fc1"),
            leaky_relu(name="act1"),
            dropout(keep_prob=0.8, seed=0, name="drop1"),
            fc(256, 10, init_scale=5e-2, name="fc2"),
        )

model, loss_fn = MLP(), cross_entropy()
opt = Adam(model.net, lr=1e-3)

x, y = np.random.rand(32, 32, 32, 3), np.random.randint(0, 10, 32)
out = x
for layer in model.net.layers:                 # forward
    out = layer.forward(out, True) if isinstance(layer, dropout) else layer.forward(out)
loss = loss_fn.forward(out, y)

grad = loss_fn.backward()
for layer in reversed(model.net.layers):       # backward
    grad = layer.backward(grad)
opt.step()                                     # update
```

The models in `tensorless/models.py` wrap exactly this loop in `Module.forward` and `Module.backward`, and `train_net` handles batching, decay and checkpointing.

The full walkthrough, with every check and training run and its original outputs, is in [`notebooks/tensorless_walkthrough.ipynb`](notebooks/tensorless_walkthrough.ipynb).

## Repository structure

```
Tensorless-NumPy-Neural-Networks/
├── tensorless/
│   ├── layers.py       # flatten, fc, leaky_relu, dropout, cross_entropy, softmax, sequential
│   ├── optim.py        # SGD, SGDM, RMSProp, Adam
│   ├── trainer.py      # DataLoader, train_net, compute_acc
│   ├── models.py       # ready-made networks (TinyNet, FullyConnectedNetwork, ...)
│   └── grad_check.py   # numerical gradient utilities
├── tests/
│   ├── test_gradients.py   # analytic vs numerical gradients for every layer and network
│   └── test_optimizers.py  # one step of each optimizer vs its update rule
├── examples/
│   └── train_cifar10.py    # end-to-end training script
├── notebooks/
│   └── tensorless_walkthrough.ipynb
└── assets/                 # banner, architecture diagram, result plots
```

## Limitations

- **MLPs only.** No convolution or pooling, so CIFAR-10 accuracy tops out around 50%. A small CNN would clear 70%, but that's a different project.
- **CPU-bound and single-threaded** beyond what NumPy's BLAS provides. A 15-epoch run takes minutes, not seconds.
- **Model definitions are fixed.** The networks in `models.py` have hard-coded layer sizes, so new architectures are built with `sequential` directly, as in the example above.
- **`keep_prob = 0` disables dropout** rather than dropping everything. That's a deliberate convention, but it differs from frameworks that use a drop probability.
- **One seed per experiment.** The optimizer comparison shows clear trends, but the gaps between momentum, RMSProp and Adam (under 1 point) are within run-to-run noise.

## Tech stack

`Python` · `NumPy` · `pytest` · `matplotlib` · `scikit-learn` (data split only) · `torchvision` (CIFAR-10 download only)

## Acknowledgements

Built while studying deep learning at USC. The numerical gradient helpers in `grad_check.py` are adapted from Stanford's CS231n.

---

<sub>Built by **Atharva Thorat** · [@AtharvaThorat](https://github.com/AtharvaThorat) · MS Computer Science @ USC</sub>
