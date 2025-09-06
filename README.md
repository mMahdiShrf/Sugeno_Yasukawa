# Synthetic Surfaces → Fuzzy-Regression (SY)

This repo has two parts:

1) **Data generation** (`mian.py`): builds three 2D surfaces on a 16×16 grid (256 points) and saves them as CSV files inside `dataset/`. It also renders 3D surface plots for a quick visual check.

2) **Fuzzy-regression notebook** (`SY.ipynb`): loads one of the generated datasets (default: `dataset/sinc_halved_freq_dataset.csv`), normalizes features/target to `[-1,1]`, learns a **Takagi–Sugeno fuzzy model** via **Fuzzy C-Means (FCM)** + **Gaussian membership functions**, then fits linear rule consequents with **L‑BFGS‑B** to minimize MSE. Finally, it reports standard regression metrics and plots the optimization convergence.

> The screenshot shows a minimal tree like:
>
> ```
> main/
> ├── dataset/
> ├── .gitignore
> ├── SY.ipynb
> ├── SY.py         # (optional; script version of the notebook if included)
> └── mian.py
> ```

---

## 1) Data generation — `mian.py`

**Surfaces** (each on `x,y ∈ [-10,10]` with 16 points per axis → 256 rows):  
- **Sinc-like:** `Z = sin(R)/R`, where `R = sqrt(x^2 + y^2)` with `Z(0,0)=1`.  
- **Saddle:** `Z = x^2 − y^2`.  
- **Cos–Sin grid:** `Z = cos(x/5) * sin(y/5)`.

For each dataset two additional dummy columns are appended (`dummy1 ∼ U[1,2]`, `dummy2 ∼ U[5,10]`) so the final CSV schema is:

```
x, y, dummy1, dummy2, z
```

**Saved files**
```
dataset/sinc_halved_freq_dataset.csv
dataset/saddle_dataset.csv
dataset/cos_sin_dataset.csv
```

Running the script will also display a 3D surface plot for each dataset.

**Run**
```bash
python mian.py
```

---

## 2) Fuzzy regression — `SY.ipynb`

Pipeline (high level):
1. **Load CSV** (default: `dataset/sinc_halved_freq_dataset.csv`) and select features (default: `['x','y']`) and the target (`z` → renamed to `Output` inside the notebook).
2. **Normalize** inputs/outputs to `[-1,1]` with `MinMaxScaler` and **split** train/test (`train_test_split`, default `test_size=0.5`).
3. **Cluster** the training inputs with **FCM** (`skfuzzy.cmeans`, default `num_clusters = 20`). The cluster centers serve as the **means** of Gaussian membership functions; the **widths** are computed from membership‑weighted distances.
4. Build a **TSK rule base** (one rule per cluster) with linear consequents:
   
\(f_k(x) = w_{0,k} + \sum_j w_{j,k} x_j\)

   and **aggregate** by normalized firing strengths.
5. **Optimize** all rule coefficients jointly using **`scipy.optimize.minimize`** (L‑BFGS‑B) to minimize MSE on the training set (a convergence curve is plotted).
6. **Evaluate** on the held‑out test set: `MSE`, `MAE`, `RMSE`, `R²`.

### Key knobs (edit in the notebook)
- `num_clusters` (default 20)
- `feature_names` (default `['x','y']`; you can include `dummy1/dummy2`)
- `test_size_param` (default 0.5)

**Launch**
```bash
jupyter lab  # or jupyter notebook
# then open SY.ipynb and Run All
```

---

## Environment

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -U numpy pandas matplotlib scikit-learn scikit-fuzzy scipy jupyter
```

---

## Outputs

- CSV files in `dataset/` (created by `mian.py`)
- 3× surface plots (from `mian.py`)
- FCM scatter + **optimization convergence** plot (inside the notebook)
- Printed regression metrics for the test set

---

## Notes

- Results change slightly across runs because random initializations (FCM and coefficients) are not seeded by default. You can set your own seeds for reproducibility.
- If `SY.py` exists, it can mirror the notebook steps as a pure Python script (`python SY.py`).

---

## License
MIT (or your choice). Update this section to match your project.
