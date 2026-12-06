# ML From Scratch

Re-implementing landmark machine learning papers from first principles in Python and NumPy, to understand what the libraries actually do.

Each project has: the paper, our own implementation, a reproduced result, and a short reflection on what we learned and where we deviated from the paper.

The projects build on each other: Project 1 does backprop by hand, Project 2 builds an autograd engine that works on NumPy arrays, and Projects 3 and 4 run on that engine instead of a deep learning framework. PyTorch is used only as a reference to check our gradients, never to train our models.

## Projects

| # | Project | Paper | Stack | Target | Status |
|---|---------|-------|-------|--------|--------|
| 01 | [MLP + Backpropagation](01_mlp_backprop/) | Rumelhart, Hinton, Williams (1986) | NumPy, manual backprop | >=97% MNIST test accuracy | Not started |
| 02 | [Autograd Engine](02_autograd/) | micrograd-style, extended to tensors | NumPy | Gradients match PyTorch (max abs diff < 1e-6) | Not started |
| 03 | [CNN & ResNet](03_cnn_resnet/) | AlexNet (2012), ResNet (2015) | NumPy + own autograd | ResNet beats an equally deep plain CNN on CIFAR-10 | Not started |
| 04 | [Transformer / mini-GPT](04_transformer/) | Vaswani et al. (2017) | NumPy + own autograd | Coherent text on tiny Shakespeare | Not started |
| 05 | [Extension](05_extension/) | TBD (see [reading list](ReadingList.md#05-extension-choose-one)) | NumPy + own autograd | TBD | Not started |

Projects 3 and 4 train on CPU, so models and datasets are kept small (shallow ResNets, CIFAR-10 subsets, short context lengths). The goal is to reproduce the qualitative result of each paper, not its absolute numbers.

## Repository structure

```
ML-from-Scratch/
├── README.md
├── TODO.md
├── ReadingList.md       # papers and resources per project
├── LICENSE
├── requirements.txt
├── pyproject.toml       # makes common/ importable (pip install -e .)
├── .gitignore
├── common/              # shared utilities: data loading, plotting, seeding
├── 01_mlp_backprop/
│   ├── README.md        # paper summary, method, results, reflection
│   ├── src/
│   ├── tests/           # e.g. gradient checking
│   └── results/         # plots, logs, final metrics
├── 02_autograd/
├── 03_cnn_resnet/
├── 04_transformer/
├── 05_extension/
└── notes/               # math derivations, reading notes
```

## Setup

Requires Python 3.11 or newer.

```bash
git clone https://github.com/Javin2005/ML-from-Scratch.git
cd ML-from-Scratch
python3 -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .               # makes `import common` work from every project
```

Run the tests from the repository root with `pytest`.

Each project folder has its own README with run instructions.

## Principles

- **Read the paper first**, derive the math on paper, then code.
- **No reference implementations** until we are stuck.
- **Verify before scaling:** gradient checks, and overfit a tiny batch before training for real.
- **Reproducible:** fixed seeds, logged hyperparameters, saved results.
- **Document honestly:** include what did not work and why.

## Per-project README template

1. Paper and one-paragraph summary
2. Method (key equations in our own words)
3. Implementation notes and design decisions
4. Results (table + plots) vs. the paper
5. Ablations / experiments
6. What we learned and what surprised us

## Results summary

_Fill in as projects finish._

| Project | Metric | Ours | Paper / baseline |
|---------|--------|------|------------------|
| 01 MLP | MNIST test accuracy | | |
| 02 Autograd | Max gradient diff vs PyTorch | | |
| 03 ResNet | CIFAR-10 test accuracy (plain vs residual) | | |
| 04 GPT | Validation loss | | |
| 05 Extension | TBD | | |

## Resources

Paper links per project are in [ReadingList.md](ReadingList.md).

- Karpathy, [*Neural Networks: Zero to Hero*](https://karpathy.ai/zero-to-hero.html)
- [*Dive into Deep Learning*](https://d2l.ai)
- 3Blue1Brown, [Neural Networks series](https://www.3blue1brown.com/topics/neural-networks)
- [Hugging Face Papers](https://huggingface.co/papers) (successor to Papers With Code, which shut down in 2025)

## Authors

- Javin Carlson ([@Javin2005](https://github.com/Javin2005))
- Samuel Jollivet ([@SamuelJollivet](https://github.com/amuelJollivet))

## License

[MIT](LICENSE)
