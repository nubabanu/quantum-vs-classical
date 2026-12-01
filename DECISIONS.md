# Decisions

Each entry: what was chosen, why, and what was rejected.

## Quantum-vs-classical experimental design

### Matched optimization, hyperparameter grids, and leakage-free preprocessing

Quantum machine learning benchmarks frequently compare tuned variational circuits against untuned or mismatched classical baselines. Here every pair shares the exact training protocol: `VQC` (`2 n L` parameters, Born readout `p(y=1) = (1 - <Z_0>) / 2` with no classical post-scaling) and `MLP` (hidden width chosen by `mlp_hidden` to match `VQC` parameter count as closely as possible) share the exact same `adam` implementation, step count, learning-rate grid, and validation split (`qvc/models.py`). Likewise, `qk_svm` (IQP fidelity kernel) and `rbf_svm` share the same `SVC(kernel="precomputed")`, `C` grid, bandwidth grid cardinality, and `3`-fold stratified CV splits (`qvc/kernels.py`). `StandardScaler`, `PCA`, and `[0, 1]` min-max scaling are fitted strictly on `x_train` per split (`qvc/data.py`). Rejected: adding a trainable classical linear head on top of `<Z_0>`, fitting PCA on the whole dataset before splitting, or giving quantum and classical models different hyperparameter search budgets.

### Heisenberg-picture density-matrix factorization for noisy quantum kernels

Evaluating an `N x N` Gram matrix with gate-level depolarizing noise via the physical compute-uncompute circuit `U(x')^dagger U(x)` requires `O(N^2)` mixed-state simulations. Because the single-qubit depolarizing channel is self-adjoint (`E^dagger = E`), propagating `|0...0><0...0|` backward through the noisy uncompute half in the Heisenberg picture is equivalent to running the forward feature map of `x'` with each noise channel placed *before* rather than after its gate (`noise_first=True` in `iqp_ops`). `noisy_kernel` (`qvc/circuits.py`) therefore computes `2 N` density matrices (`rho(x_i)` and `sigma(x_j)`) and forms `K[i, j] = tr(rho(x_i) sigma(x_j))` by one matrix product, verified to `1e-12` against direct pair-by-pair circuit execution in `tests/test_circuits.py`. Rejected: simulating `O(N^2)` `default.mixed` circuits per seed and noise level, or applying noise only once at the end of the circuit instead of after every gate.

### Exact parameter-shift shot gradients and QPU circuit-read accounting

On hardware, VQC gradients cannot use statevector backpropagation. Since every trainable angle sits in a Pauli rotation (`RZ` or `RY`), `shot_gradient` (`qvc/models.py`) evaluates the exact parameter-shift rule across `2 P + 1` circuits per training example, sampling each expectation from `Binomial(shots, p)` and recording the exact QPU budget `steps * (2 P + 1) * N_train * shots` (`qvc/summary.py`). Inference shot noise is evaluated separately (`shots_study` in `qvc/run.py`) by sampling test readout probabilities and Gram entries without confounding optimization noise with readout noise. Rejected: finite-difference gradients, Gaussian approximations to binomial shot counts near `p = 0` or `1`, or reporting simulator wall time without QPU circuit-execution counts.

### Paired split-level t-intervals and exact sign tests

All five models are evaluated on the exact same `10` stratified train/test splits per dataset, so `qvc/stats.py` analyzes paired per-seed differences `a_s - b_s`, reporting the `95%` Student-`t` interval alongside win/tie/loss counts and an exact two-sided binomial sign test on non-tied splits. `verdict` returns `"cannot tell"` whenever the `95%` interval straddles `0`. Furthermore, every circuit is cross-checked against both a standalone Kronecker-product NumPy statevector simulator (`tests/reference.py`) and Qiskit (`tests/test_qiskit.py`). Rejected: unpaired error bars across splits, which obscure split-to-split variance, or trusting a single quantum framework's gate conventions unchecked.

## Checks and CI

### pre-commit runs the checks

One file, `.pre-commit-config.yaml`, lists every check with a pinned version. The same hooks run locally before each commit and in CI on every push (job `pre-commit` in `.github/workflows/ci.yml`), so a check cannot pass in one place and fail in the other. Rejected: a Makefile or a script, which runs only when someone remembers it, and pre-commit.ci, which needs a GitHub App with write access to the repository.

### Basic file checks (pre-commit-hooks)

`check-yaml` and `check-toml` stop config files that would not parse, `check-merge-conflict` stops leftover conflict markers, `check-added-large-files` stops a file over 500 kB from being committed by accident, and two fixers remove trailing spaces and add the final newline, so diffs show only real changes. No hook touches `results/`: those files are written by code and must stay byte for byte as it wrote them.

### ruff check and ruff format

One fast tool for lint, import order and formatting. It used to run as a step of the test job; now it runs once, in the pre-commit job, at the same version (0.17.6) as in `requirements-dev.txt`. Rejected: flake8, isort and black, three tools for what ruff does alone.

### Strict static typing, dead-code detection, and module boundaries

`mypy --strict` (`2.4.1`) checks `qvc/`, `scripts/`, and `tests/` (`qvc/py.typed` marks the package as typed). `vulture` (`2.16`) flags unused functions, variables, and imports, and `import-linter` (`2.17`) enforces a four-layer architecture (`run -> summary -> models | kernels | data | stats -> circuits`) plus mutual independence of `qvc.models`, `qvc.kernels`, `qvc.data`, and `qvc.stats`. Rejected: leaving `mypy` off or allowing cross-imports between gradient models, kernel SVMs, dataset splitters, and statistical tests.

### typos

Finds misspelled words in code, comments and the README. It knows a list of common misspellings and flags nothing else, so most names and units pass. It only reports: a German word or a name that looks like a misspelling would otherwise be "corrected" in place. `pyproject.toml` lets through Jimmy Ba, of Kingma and Ba (Adam). Rejected: codespell, which does the same with a longer list of exceptions to keep.

### actionlint

Checks the workflow files before they are pushed: syntax, `${{ }}` expressions, the inputs of known actions, and every `run:` script through ShellCheck where ShellCheck is installed (as on GitHub's runners). Rejected: finding these errors only when a run fails.

### zizmor

Security checks for the workflows: actions not pinned to a commit, the checkout token left in the workspace, permissions wider than needed, values from outside pasted into shell commands. Rejected: reviewing workflows by eye only; zizmor knows the attacks that have hit real projects and runs on every change.

### gitleaks

Stops a commit that contains a key, a token or a password. Before a commit it reads what is staged; in CI, where nothing is staged, the step "No secret in any commit" reads the whole history (hence `fetch-depth: 0`). GitHub's secret scanning and push protection are on as well, but they act only when a commit reaches GitHub; gitleaks stops it before it leaves the machine. Rejected: the gitleaks GitHub Action, a second copy of the same tool with a version of its own to keep up to date.

### Coverage in the run summary

The tests run under coverage.py (`coverage run -m pytest`, with branch coverage), and `coverage report --format=markdown` writes the table into the run summary, so every run shows what the tests reach. Coverage counts the package `qvc/`; the full run (`run.py`, `summary.py`) runs in the smoke step. The floor `fail_under = 65` in `pyproject.toml` fails the run when coverage drops: 69.5 % on 29 Nov 2026, rounded down to the multiple of 5 at least one point below, so that a small difference between Linux and Windows runs cannot fail it. Rejected: Codecov, a third-party app with a token; coverage comments on pull requests, which need a bot with write access; pytest-cov, a plugin for what one more command does.

### pip-audit

`.github/workflows/pip-audit.yml` installs the packages the way CI installs them for the tests and checks every installed package, the dependencies of the dependencies included, against the Python advisory database: on pull requests, on pushes to `main` and every Monday, because new advisories appear without any change here. Rejected: Dependabot alerts alone, which see only the packages named in the requirement files, and `pypa/gh-action-pip-audit`, a wrapper around the same tool whose last release is from August 2024.

### Actions pinned to commit SHAs

A tag such as `v7` can be moved to other code; a commit SHA cannot. The version stays as a comment, and Dependabot updates both. Every checkout sets `persist-credentials: false`, because no job pushes, and the token of every job may only read the repository (`contents: read`); only the CodeQL job may also write its findings (`security-events: write`). Rejected: tags, which trust the action's owner and everyone who can push to it.

### Dependabot

Once a week, one grouped pull request per ecosystem: GitHub Actions, the pre-commit hooks and pip (`requirements*.txt`). A release is proposed only when it is seven days old, so a broken or hijacked release is usually withdrawn before it gets here. `requirements.txt` holds the versions the published results were made with (PennyLane, scikit-learn). Its pull requests are never merged automatically: a bump to one of these pins needs a new run first, and is merged together with that run's results or closed. Rejected: Renovate, which needs an app, and updating by hand, which does not happen.

### CodeQL

GitHub's code scanning for the Python code: injection, path traversal, unsafe deserialisation, weak cryptography. It runs on pushes to `main` and on pull requests, and its findings appear under Security > Code scanning. Rejected: Bandit, which looks at one statement at a time, while CodeQL follows a value from where it enters to where it is used.

### CONTRIBUTING.md

The contributor guide (setup, checks, layout, rules for every change) is `CONTRIBUTING.md`, the file GitHub links when someone opens an issue or a pull request. Rejected: rules spread over the README, where nobody looks for them before a change.
