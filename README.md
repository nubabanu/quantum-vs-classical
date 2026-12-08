# quantum-vs-classical

[![ci](https://github.com/zuhalsicim/quantum-vs-classical/actions/workflows/ci.yml/badge.svg)](https://github.com/zuhalsicim/quantum-vs-classical/actions/workflows/ci.yml)

Can a small quantum model beat a classical model that gets the same data, the same tuning and about the same
number of parameters? No. On none of the four datasets was the better quantum model more accurate than the best
classical one, and on breast cancer it was 0.7 points worse (95 % interval -1.1 to -0.3). The numbers are in
[`results/summary.json`](results/summary.json), and [CI](https://github.com/zuhalsicim/quantum-vs-classical/actions/workflows/ci.yml)
rebuilds that summary from the raw records and checks every number in this file against it.

To reproduce: `python -m qvc.run --config configs/full.json --results results` (88 minutes with 10 worker
processes on a 16-thread AMD CPU; `configs/smoke.json` runs the same pipeline in seconds).

I built a variational quantum classifier (VQC) and a quantum kernel SVM in PennyLane and
measured them against logistic regression, an RBF SVM and a small MLP on four datasets, over 10 train/test
splits, with paired statistics. Everything runs on a CPU simulator, with shot noise, a depolarizing noise model and
2 to 10 qubits.

## What I found

No. On none of the four datasets was the better quantum model more accurate than the best classical one. On
breast cancer it was 0.7 points worse (95 % interval -1.1 to -0.3). On moons, iris and circuit labels the
difference was too small to tell.

The quantum kernel did as well as the RBF SVM on every dataset, within 0.7 points, and the reason is plain. On
breast cancer, cross-validation chose small bandwidths (median 0.15 on four qubits), where the kernel entries
average 0.962 with a spread of 0.031. There the quantum kernel behaves like a smooth classical kernel, and it
performs like one. At bandwidth 1 the kernel concentrates as qubits are added: its mean off-diagonal entry falls
from 0.694 at 2 qubits to 0.013 at 10.

The VQC lost to the RBF SVM on iris (-2.0 points), breast cancer (-4.0) and circuit labels (-6.8), and tied on
moons. It beat the MLP with the same number of parameters once, on moons, by 9.7 points (6.2 to 13.1). With 13
parameters the MLP is too small to bend around two half-moons, and the re-uploading circuit is not. On breast
cancer its probabilities were also the worst of the five: log loss 0.306, where the other four models were between
0.099 and 0.104.

Circuit labels is the dataset I built for the VQC: its true rule is a circuit of the VQC's own shape. The VQC still
reached only 83.7 %, against 90.5 % for the RBF SVM, and its training loss stopped at 0.409 on average. The rule was
representable, but training from a random start did not find it.

The gap grows with the number of qubits. On breast cancer with 2 to 10 principal components, the MLP went from
94.8 % to 97.5 % and the VQC stayed between 90.6 % and 93.3 %, so its deficit to the MLP grew from 1.5 to 6.9
points. One VQC training took 5.5 s at 2 qubits and 1,123 s at 10; the MLP took 0.38 to 0.52 s at every size.

One result went the other way. At 10 qubits the quantum kernel was 0.4 points above the RBF SVM (0.1 to 0.6; 5
wins, 5 ties, no loss). That is less than one test tumour per split (one tumour is 0.6 points), the MLP and
logistic regression were as accurate on the same splits (97.5 % and 97.4 %, against 97.4 %), and with 32 paired
comparisons in this study, one interval off zero by chance would be no surprise.

Shots cost the two models very differently. The VQC kept its accuracy at 100 shots per prediction (91.2 % against
91.7 % exact on breast cancer). The kernel SVM needs one estimated entry per pair of points, and it still lost 2.7
points at 10,000 shots per entry (93.3 % against 96.0 %), and 11.2 points at 100. Training the VQC on
parameter-shift gradients from 1,000 shots changed its accuracy by -0.4 points (-1.2 to 0.4), but one such training
on breast cancer is 3,900,400 circuits and 3,900,400,000 shots.

Noise hurt the probabilities, not the labels. With depolarizing noise of p = 0.03 after every gate the VQC kept its
accuracy on breast cancer (91.8 % against 91.7 %), but its log loss went from 0.306 to 0.602, close to the 0.693 of
a coin flip, because the noise pulls every probability towards one half. For a model whose output is meant to be a
probability, that is the part that breaks first.

## Run it

```
python -m venv .venv
.venv/bin/pip install -r requirements-dev.txt        # on Windows: .venv\Scripts\pip
python -m qvc.run --config configs/full.json --results results
python scripts/make_tables.py
pytest -q
```

`qvc.run` writes `results/runs.json` (every model on every split), `results/environment.json` and
`results/summary.json`. The full run took 88 minutes with 10 worker processes on a 16-thread AMD CPU, most of it
for the VQC at 8 and 10 qubits. Finished jobs are cached in `.cache/`, so an interrupted run continues where it
stopped. `configs/smoke.json` runs the same pipeline in seconds, and CI runs it on every push.

The code is in `qvc/`: `circuits.py` has every PennyLane circuit, `models.py` the VQC, the MLP, Adam and the
parameter-shift gradient, `kernels.py` the SVMs, the shot sampling and the noisy Gram matrices.

## Limits

Everything here ran on a classical simulator, which computes the exact state. With 2 to 10 qubits every model in
this repo is easy to simulate, so the setup cannot show a speed-up, and I did not look for one. What it can show is
how good these models are as models, next to classical ones with the same data and tuning.

The datasets are small and have at most 10 features after PCA. Classical models are strong in that regime. Larger
or more structured data could change the picture, but I have not measured that.

I used one circuit design for the VQC (3 re-uploading layers, RZ and RY, a CNOT ring) and one feature map for the
kernel (IQP, 2 repeats). Other designs, more layers or a trained kernel might do better. I searched only over the
learning rate, C and the bandwidth.

The VQC and the MLP pick their learning rate on one validation split, the SVMs use 3-fold cross-validation. Each
matched pair uses the same scheme, but the two pairs differ.

The noise model is one depolarizing channel after every gate, and a symmetric readout bit-flip of probability 0.01
on each measured qubit. On moons, with that readout channel and no gate noise, exact probabilities on the analytic
simulator give a paired accuracy difference of 0.8 points (95 % interval -0.9 to 2.5) between the better quantum
model and the best classical model. The per-seed scores are in
[`results/readout_moons.json`](results/readout_moons.json). A real device also has crosstalk, decay that depends on
gate time, and limited connectivity that adds SWAP gates. I used no error mitigation.

The shot study samples the test predictions of the exactly trained VQC. Training on shots ran at two shot counts
only, with the learning rate the exact run had picked.

Ten splits on small test sets give wide intervals: iris has 30 test flowers, so one flower is 3.3 points. The
results block always prints the paired difference between the better quantum model and the best classical model,
with its 95 % interval, for every dataset. "Cannot tell" means the data cannot separate two models, not that they
are equal. On breast cancer that interval is negative.

## Results

Every number in this block is generated from [`results/summary.json`](results/summary.json) by
`scripts/make_tables.py`. CI fails if the block and the file disagree, and `scripts/recount.py` checks every number
in this README against the result files.

<!-- results:start -->
<!-- generated by scripts/make_tables.py from results/summary.json -->

**Test accuracy in %**, mean over 10 splits, 95 % interval in brackets.

| dataset | qubits | train / test | VQC | quantum kernel SVM | MLP | RBF SVM | logistic regression |
|---|---|---|---|---|---|---|---|
| moons | 2 | 140 / 60 | 94.0 (91.1 to 96.9) | 95.5 (93.5 to 97.5) | 84.3 (80.9 to 87.8) | 95.2 (93.8 to 96.5) | 83.8 (81.1 to 86.6) |
| iris | 4 | 70 / 30 | 94.7 (91.9 to 97.5) | 96.0 (94.5 to 97.5) | 95.0 (92.0 to 98.0) | 96.7 (94.4 to 98.9) | 94.0 (91.1 to 96.9) |
| breast cancer | 4 | 398 / 171 | 91.7 (89.5 to 93.9) | 96.0 (95.3 to 96.8) | 96.1 (95.1 to 97.2) | 95.7 (95.0 to 96.4) | 96.2 (95.2 to 97.2) |
| circuit labels | 4 | 140 / 60 | 83.7 (81.2 to 86.1) | 90.2 (87.4 to 93.0) | 86.8 (83.8 to 89.9) | 90.5 (88.0 to 93.0) | 79.8 (77.8 to 81.8) |

**Test log loss** (lower is better; 0.693 is a coin flip), mean over the same splits.

| dataset | VQC | quantum kernel SVM | MLP | RBF SVM | logistic regression |
|---|---|---|---|---|---|
| moons | 0.229 | 0.172 | 0.307 | 0.111 | 0.320 |
| iris | 0.266 | 0.110 | 0.155 | 0.110 | 0.194 |
| breast cancer | 0.306 | 0.099 | 0.101 | 0.104 | 0.104 |
| circuit labels | 0.447 | 0.337 | 0.406 | 0.245 | 0.505 |

**Paired differences in accuracy points**, quantum minus classical on the same split: mean (95 % interval), then wins/ties/losses for the quantum model.

| dataset | VQC minus MLP | quantum kernel minus RBF SVM | VQC minus RBF SVM | quantum kernel minus logistic regression |
|---|---|---|---|---|
| moons | +9.7 (+6.2 to +13.1), 9/1/0 | +0.3 (-1.5 to +2.2), 5/2/3 | -1.2 (-4.5 to +2.1), 4/2/4 | +11.7 (+9.2 to +14.2), 10/0/0 |
| iris | -0.3 (-1.7 to +1.0), 1/7/2 | -0.7 (-2.2 to +0.8), 1/6/3 | -2.0 (-3.7 to -0.3), 0/5/5 | +2.0 (0.0 to +4.0), 4/6/0 |
| breast cancer | -4.4 (-6.7 to -2.2), 0/0/10 | +0.4 (-0.2 to +0.9), 5/2/3 | -4.0 (-6.1 to -1.8), 0/1/9 | -0.2 (-0.9 to +0.6), 4/1/5 |
| circuit labels | -3.2 (-6.1 to -0.2), 2/2/6 | -0.3 (-1.7 to +1.0), 3/4/3 | -6.8 (-9.8 to -3.9), 0/0/10 | +10.3 (+7.1 to +13.6), 10/0/0 |

**Best quantum model minus best classical model**, accuracy points on the same split. For each split this is the higher of the two quantum accuracies minus the higher of the three classical accuracies: mean (95 % interval), then wins/ties/losses for the quantum side.

| dataset | paired difference |
|---|---|
| moons | +0.8 (-1.2 to +2.9), 6/1/3 |
| iris | 0.0 (-1.1 to +1.1), 1/8/1 |
| breast cancer | -0.7 (-1.1 to -0.3), 1/0/9 |
| circuit labels | -1.0 (-2.4 to +0.4), 2/3/5 |

Parameters, VQC and MLP: moons 12 and 13, iris 24 and 25, breast cancer 24 and 25, circuit labels 24 and 25. Both trained with Adam for 200 full-batch steps, learning rate picked from 3 values on the same validation split.

**Shot noise.** Test accuracy in % / log loss when every circuit is read a finite number of times (trained models unchanged; the kernel SVM refit on the sampled training Gram matrix).

| shots | VQC, moons | VQC, iris | VQC, breast cancer | VQC, circuit labels | kernel, moons | kernel, iris | kernel, breast cancer | kernel, circuit labels |
|---|---|---|---|---|---|---|---|---|
| 10 | 89.5 / 0.304 | 88.0 / 0.353 | 87.6 / 0.352 | 76.8 / 0.533 | 81.5 / 0.438 | 73.7 / 0.534 | 76.2 / 0.482 | 73.0 / 0.529 |
| 100 | 94.0 / 0.228 | 92.3 / 0.270 | 91.2 / 0.309 | 83.0 / 0.451 | 81.2 / 0.406 | 85.3 / 0.315 | 84.9 / 0.359 | 71.7 / 0.540 |
| 1,000 | 93.8 / 0.229 | 94.3 / 0.265 | 91.9 / 0.306 | 83.0 / 0.448 | 82.8 / 0.399 | 92.3 / 0.185 | 91.0 / 0.233 | 77.3 / 0.493 |
| 10,000 | 94.2 / 0.228 | 95.0 / 0.266 | 91.8 / 0.306 | 84.0 / 0.447 | 86.3 / 0.341 | 94.3 / 0.137 | 93.3 / 0.172 | 83.0 / 0.428 |
| exact | 94.0 / 0.229 | 94.7 / 0.266 | 91.7 / 0.306 | 83.7 / 0.447 | 95.5 / 0.172 | 96.0 / 0.110 | 96.0 / 0.099 | 90.2 / 0.337 |

**Training on shots.** The VQC trained again with parameter-shift gradients from a finite number of reads per circuit (same start, learning rate and steps); test accuracy in % / log loss on exact probabilities.

| training | moons | iris | breast cancer | circuit labels | reads for one training on breast cancer |
|---|---|---|---|---|---|
| exact gradients | 94.0 / 0.229 | 94.7 / 0.266 | 91.7 / 0.306 | 83.7 / 0.447 | none (simulator) |
| 100 shots | 94.5 / 0.229 | 95.3 / 0.265 | 91.9 / 0.305 | 82.8 / 0.449 | 390,040,000 |
| 1,000 shots | 94.0 / 0.229 | 94.7 / 0.260 | 91.3 / 0.305 | 83.8 / 0.446 | 3,900,400,000 |

**Depolarizing noise** after every gate with probability p, exact probabilities. Test accuracy in % / log loss.

| p | VQC, moons | VQC, iris | VQC, breast cancer | VQC, circuit labels | kernel, moons | kernel, iris | kernel, breast cancer | kernel, circuit labels |
|---|---|---|---|---|---|---|---|---|
| 0 | 94.0 / 0.229 | 94.7 / 0.266 | 91.7 / 0.306 | 83.7 / 0.447 | 95.5 / 0.172 | 96.0 / 0.110 | 96.0 / 0.099 | 90.2 / 0.337 |
| 0.001 | 94.0 / 0.235 | 94.7 / 0.284 | 91.7 / 0.322 | 83.7 / 0.457 | 95.7 / 0.173 | 96.0 / 0.111 | 96.1 / 0.100 | 89.8 / 0.339 |
| 0.003 | 94.0 / 0.248 | 94.3 / 0.318 | 91.7 / 0.353 | 83.5 / 0.476 | 95.7 / 0.174 | 96.0 / 0.111 | 96.0 / 0.100 | 89.5 / 0.342 |
| 0.01 | 94.0 / 0.292 | 94.0 / 0.422 | 91.9 / 0.445 | 83.8 / 0.535 | 95.2 / 0.177 | 96.3 / 0.111 | 96.0 / 0.100 | 89.3 / 0.351 |
| 0.03 | 94.0 / 0.402 | 93.7 / 0.595 | 91.8 / 0.602 | 83.8 / 0.636 | 95.2 / 0.183 | 94.0 / 0.138 | 95.8 / 0.108 | 89.5 / 0.388 |

**Scaling with qubit count**, breast cancer reduced to 2 to 10 principal components (one qubit each). Accuracy in %, mean over the splits; the difference columns are quantum minus classical in points (95 % interval). Kernel entries are the off-diagonal training entries; spread is their standard deviation. Training time is one refit on the simulator.

| qubits | amplitudes | VQC | MLP | VQC minus MLP | quantum kernel | RBF SVM | kernel minus RBF | kernel entries at bandwidth 1, mean / spread | at the chosen bandwidth | chosen bandwidth, median | VQC training s | MLP training s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 4 | 93.3 | 94.8 | -1.5 (-2.3 to -0.7) | 94.4 | 94.4 | +0.1 (-0.4 to +0.5) | 0.694 / 0.238 | 0.965 / 0.031 | 0.2 | 5.49 | 0.428 |
| 4 | 16 | 91.7 | 96.1 | -4.4 (-6.7 to -2.2) | 96.0 | 95.7 | +0.4 (-0.2 to +0.9) | 0.278 / 0.241 | 0.962 / 0.031 | 0.15 | 15.6 | 0.376 |
| 6 | 64 | 91.3 | 96.8 | -5.6 (-7.0 to -4.1) | 96.8 | 96.5 | +0.4 (-0.2 to +0.9) | 0.076 / 0.104 | 0.971 / 0.027 | 0.2 | 45.6 | 0.396 |
| 8 | 256 | 91.6 | 96.9 | -5.3 (-7.3 to -3.2) | 97.2 | 96.5 | +0.6 (-0.1 to +1.4) | 0.029 / 0.043 | 0.980 / 0.018 | 0.075 | 230 | 0.434 |
| 10 | 1,024 | 90.6 | 97.5 | -6.9 (-8.5 to -5.3) | 97.4 | 97.0 | +0.4 (+0.1 to +0.6) | 0.013 / 0.017 | 0.962 / 0.034 | 0.1 | 1,123 | 0.521 |
<!-- results:end -->

## How the comparison is set up

### Data

Moons has 200 points with noise 0.2 and two features. Iris is versicolor against virginica, the two species that
overlap: 100 flowers, four features. Breast cancer (Wisconsin) has 569 tumours with 30 features, reduced to four
principal components (2 to 10 in the scaling study). Circuit labels has 200 uniform random points in four
dimensions, labelled by a random circuit of exactly the VQC's shape; points closer than 0.1 to its decision
boundary are dropped. I built that last one so the VQC can represent the true rule exactly. If the quantum model
cannot win there, the data is not the problem.

Each seed is one stratified split with 30 % for testing, and all five models get the same split. Every feature is
scaled to [0, 1] with the minimum and maximum of the training part, and the PCA is fitted on the training part only.
All models see the same numbers.

### Models

The VQC has one qubit per feature. Each of 3 layers writes the features in again as `RY(pi x)` rotations, then
applies a trainable RZ and RY on every qubit and a ring of CNOTs. This is data re-uploading. The probability for
class 1 is the probability of reading 1 on the first qubit, `(1 - <Z>) / 2`. I add no classical bias or scale, so
the output is a Born probability and nothing else.

The MLP has one hidden tanh layer, as wide as it takes to get about as many parameters as the VQC (24 against 25
on four features). Both train through the same code: binary cross-entropy, the same Adam, 200 full-batch steps, a
learning rate from {0.01, 0.03, 0.1} picked on the same validation split, then a refit on the whole training part
from the same start.

The quantum kernel is the fidelity `|<psi(x)|psi(x')>|^2` of an IQP-type feature map (Havlicek et al. 2019): two
repeats of Hadamards, `RZ(a_i)` and `ZZ(a_i a_j)` on every pair, with `a = bandwidth * pi * x`. On a QPU each entry
is the share of 0...0 outcomes after `U(x)` and then `U(x')^dagger`. The quantum kernel SVM and the RBF SVM run
through the same function: the same SVC on a precomputed Gram matrix, the same 5 values of C, 5 bandwidths each, the
same 3-fold cross-validation. Only the Gram matrix differs. Logistic regression is tuned on the same folds.

### Statistics

Each comparison is paired: per seed, the difference between two models on the same test set. I report the mean
over the 10 seeds with a 95 % t-interval and the wins, ties and losses; `results/summary.json` also has an exact
sign test for each pair. I call a difference real only when the whole interval is on one side of zero.

### Shots and noise

A QPU gives counts, not probabilities. The number of 1s in S reads is Binomial(S, p), and that is how I sample.
For the kernel every off-diagonal Gram entry is the share of 0...0 outcomes in S runs. The trained models stay as
they are, and the kernel SVM is refit on the sampled training Gram matrix. For training on shots, every gradient
comes from the parameter-shift rule: per sample and step one plain circuit and two shifted ones per weight, each
read S times.

The noise model is a depolarizing channel with probability p after every gate, on every qubit the gate touches,
simulated with density matrices (`default.mixed`). For the noisy kernel I do not simulate one circuit per pair. In
the Heisenberg picture, the noisy uncompute half run backwards on `|0...0><0...0|` is the same feature map with
each channel moved in front of its gate, because the depolarizing channel is its own adjoint. So every entry is
`tr(rho sigma)` of two density matrices, and the cost grows with the number of samples instead of pairs. A test
checks this against the noisy circuit itself.

### Checks

The tests compare the circuits with my own NumPy simulator and with Qiskit, the parameter-shift rule with automatic
differentiation, the binomial shot model with PennyLane's sampler, the noisy kernel shortcut with the noisy
circuit, and the parameter counts of the two trained models. `tests/test_claims.py` checks every statement in
"What I found" against `results/summary.json`. CI runs the tests, rebuilds the tables, recounts every number in this
file, recomputes the summary from the raw records and runs the whole pipeline on a tiny config.

## Reading

- Havlicek et al., Supervised learning with quantum-enhanced feature spaces, Nature 567 (2019).
- Perez-Salinas et al., Data re-uploading for a universal quantum classifier, Quantum 4 (2020).
- Schuld, Sweke, Meyer, Effect of data encoding on the expressive power of variational quantum machine learning
  models, Phys. Rev. A 103 (2021).
- Schuld et al., Evaluating analytic gradients on quantum hardware, Phys. Rev. A 99 (2019).
- Shaydulin and Wild, Importance of kernel bandwidth in quantum machine learning, Phys. Rev. A 106 (2022).
- Thanasilp et al., Exponential concentration in quantum kernel methods, Nature Communications 15 (2024).
- Bowles, Ahmed, Schuld, Better than classical? The subtle art of benchmarking quantum machine learning models,
  arXiv:2403.07059 (2024).

**Author:** [Zuhal Karadavut (Zuhal Sicim · @zuhalsicim)](https://zuhalsicimkaradavut.com)
