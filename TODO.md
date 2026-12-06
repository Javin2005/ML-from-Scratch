# TODO

## Phase 0: Setup and Python/NumPy (week 0)

- [x] Create GitHub repo `ML-from-Scratch`
- [x] Add README, TODO, reading list, `.gitignore`
- [x] Add MIT `LICENSE` (fill in both names)
- [x] Create folder structure (`common/`, `01_...` to `05_...`, `notes/`)
- [x] Set up venv
- [ ] Both: fresh clone, `pip install -r requirements.txt`, `pip install -e .`, check `import numpy, torch, common` works
- [ ] Agree on workflow: who does what, branch + PR rules (see "Working together" below)
- [ ] Python crash course: classes and dunder methods, comprehensions, slicing
- [ ] NumPy drills: shapes, `@`, `axis`, broadcasting, vectorizing a loop
- [ ] Write `common/` helpers: seeding, MNIST loader, plotting
  - Don't download MNIST from yann.lecun.com (often unavailable); use a mirror and cache it under `data/`
- [ ] First commit and push

## Phase 1: MLP + Backprop (weeks 1-2)

- [ ] Read the paper (abstract, figures, method)
- [ ] Derive forward pass and gradients on paper (chain rule, per layer); save in `notes/`
- [ ] Write spec: layers, parameter shapes, input/output shapes per function
- [ ] Implement initialization, forward pass, loss (softmax + cross-entropy)
- [ ] Implement backward pass
- [ ] **Gradient check** against numerical gradients
- [ ] Overfit a tiny batch (loss -> ~0)
- [ ] Mini-batch SGD training loop on MNIST
- [ ] Experiments: learning rate, hidden size, init scheme, activation
- [ ] Plot loss and accuracy curves; reach >=97% test accuracy
- [ ] Project README with results and reflection; tag `v0.1-mlp`

## Phase 2: Autograd Engine (weeks 3-5)

The engine has to work on NumPy arrays (not scalars), because Projects 3 and 4 train on it.

- [ ] Watch/read Karpathy's micrograd lecture in stages, pausing to predict next step
- [ ] Warm-up: scalar `Value` engine (data, grad, parents, op, `backward()` via topological sort)
- [ ] Design the tensor version: what a node stores, how each op registers its backward, how gradients accumulate
- [ ] Elementwise ops via dunder methods (+, -, *, /, **, neg) **including broadcasting**: gradients must be summed back to the input's shape
- [ ] Matmul, reductions (sum, mean, max) with `axis`, reshape/transpose, indexing
- [ ] Activations and numerics: ReLU, tanh, exp, log, numerically stable log-softmax / cross-entropy
- [ ] Optimizers: SGD (+ momentum), Adam
- [ ] Test every op against PyTorch with pytest (random shapes, including broadcast cases)
- [ ] Rebuild the Phase 1 MLP on the engine; must match Phase 1 results
- [ ] Reflect: how does this differ from Project 1's manual backprop?
- [ ] Project README; tag `v0.2-autograd`

## Phase 3: CNN and ResNet (weeks 6-8)

- [ ] Read AlexNet and ResNet papers; note the degradation problem
- [ ] Add conv2d to the engine (im2col approach), plus max-pool; test against PyTorch
- [ ] Add BatchNorm (train vs eval mode) and Dropout; test against PyTorch
- [ ] Profile one training step; keep the model and data small enough for CPU
- [ ] Implement a plain CNN; train on CIFAR-10 (subset if needed); baseline accuracy
- [ ] Add data augmentation, BatchNorm, Dropout; measure each effect
- [ ] Implement residual blocks and a small ResNet
- [ ] **Ablation:** same depth with and without skip connections
- [ ] Compare training curves at increasing depth
- [ ] Project README with plots; tag `v0.3-cnn-resnet`

## Phase 4: Transformer / mini-GPT (weeks 9-11)

- [ ] Read "Attention Is All You Need"; derive scaled dot-product attention by hand
- [ ] Track tensor shapes through every step on paper first
- [ ] Add missing engine ops: embedding lookup, softmax along an axis, masking, LayerNorm, batched matmul; test against PyTorch
- [ ] Implement tokenizer (character level) and data pipeline for tiny Shakespeare
- [ ] Implement single-head causal self-attention
- [ ] Extend to multi-head attention
- [ ] Add positional encoding, residuals, LayerNorm, feed-forward block
- [ ] Assemble decoder-only model and training loop
- [ ] Overfit a tiny batch, then train properly; track train/val loss
- [ ] Generate text; experiment with temperature and context length
- [ ] Project README with samples and loss curves; tag `v0.4-transformer`

## Phase 5: Extension (weeks 12-13)

- [ ] Choose one: VAE / DQN / DDPM
- [ ] Read paper, derive core objective
- [ ] Implement on the engine, verify on a small problem, document
- [ ] Project README; tag `v0.5-extension`

## Phase 6: Polish (week 14)

- [ ] Fill in the results table in the main README
- [ ] Clean code, add docstrings and comments for non-obvious parts
- [ ] Verify setup instructions work from a fresh clone (both macOS and Linux)
- [ ] Add plots/GIFs to READMEs
- [ ] Write a short blog-style summary of lessons learned
- [ ] Pin the repo on GitHub profile and link it from CV

## Working together

- [ ] Both of us derive the math for every project, even for parts the other one codes
- [ ] Short-lived branches per feature (e.g. `autograd/broadcasting`), merged through a PR the other person reviews
- [ ] `main` always passes `pytest`
- [ ] Commit small and often, with clear messages
- [ ] Keep derivations in `notes/`
- [ ] After each project: write down 3 things that surprised us
