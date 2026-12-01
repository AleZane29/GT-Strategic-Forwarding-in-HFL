# Strategic Forwarding in Hierarchical Federated Learning

A self-interested aggregator may discard updates from clients that depend on it.
The model calculates the Nash equilibrium, the Price of Anarchy, the impact of a
server-provided reward, and the dynamics involving alternating roles.

## How to run

Required Python 3.10+, `numpy`, `matplotlib`.

```bash
pip install numpy matplotlib pytest
export PYTHONPATH=src

python -m hfl.dcurve             # print d(q) fit
python experiments/run\_all.py    # run all experiments
python experiments/run\_all.py exp1 exp3   # run few experiments
```

Example:

```python
from hfl.model import Params
from hfl.equilibrium import price\_of\_anarchy

P = Params(J=1, m=30, n\_direct=5, p=0.5, eps=0.1, c=8.0)
r = price\_of\_anarchy(P)
print(r\["alpha\_ne"], r\["alpha\_so"], r\["poa"])   # \~0.07, 1.0, \~1.52
```
