# Generalized Advantage Estimation

From scratch implementation of Generalized Advantage Estimation based on [High-Dimensional Continuous Control Using Generalized Advantage Estimation](https://arxiv.org/abs/1506.02438).

### Clone and install dependencies

```
git clone https://github.com/aldipiroli/gae.git
cd gae && uv sync
```

### Training

```
uv run gae/train.py gae/configs/gae.yaml
```

### Evaluate Policy

```
uv run gae/evaluate.py gae/configs/gae.yaml --ckpt path/to/ckpt
```

### Qualitative Results
