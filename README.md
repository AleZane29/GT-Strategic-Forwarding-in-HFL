# Strategic Forwarding in Hierarchical Federated Learning

A self-interested aggregator may discard updates from clients that depend on it.
The model calculates the Nash equilibrium, the Price of Anarchy, the impact of a
server-provided reward, and the dynamics involving alternating roles.

## How to run

Required Python 3.10+, `numpy`, `matplotlib`.

```bash
pip install numpy matplotlib pytest
export PYTHONPATH=src # $env:PYTHONPATH="src" for PowerShell

python -m hfl.dcurve             # print d(q) fit
python experiments/run_all.py    # run all experiments
python experiments/run_all.py exp1 exp3   # run few experiments
```

Example:

```python
from hfl.model import Params
from hfl.equilibrium import price_of_anarchy

P = Params(J=1, m=30, n_direct=5, p=0.5, eps=0.1, c=8.0)
r = price_of_anarchy(P)
print(r["alpha_ne"], r["alpha_so"], r["poa"])   # ~0.07, 1.0, ~1.52
```
