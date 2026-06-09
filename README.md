# Rock Density Prediction from X-Ray Signal — Regression Comparison

A machine learning project that predicts **rock density (kg/m³)** from
rebound X-ray signal strength (nHz) and benchmarks multiple regression models.

---

##  Dataset

- **File:** `rock_density_xray.csv`
- **Size:** ~1,000 samples
- **Features:**

| Column | Renamed | Description |
|--------|---------|-------------|
| `Rebound Signal Strength nHz` | `Signal` | X-ray rebound signal frequency |
| `Rock Density kg/m3` | `Density` | Rock density (target) |

- **Target:** `Density` (continuous — regression task)

---

## Exploratory Data Analysis

- Scatterplot of `Signal` vs `Density` to visualize the relationship
- Non-linear pattern observed → motivates trying polynomial and ensemble models

---

## Preprocessing

- Renamed columns for simplicity: `Signal`, `Density`
- Reshaped `X` to 2D array for scikit-learn compatibility
- Split: **90% training / 10% test** (`test_size=0.1, random_state=101`)

---

## Custom Evaluation Function

```python
def run_model(model, X_train, y_train, X_test, y_test):
    """
    Fits model, prints MAE and RMSE,
    and plots predictions over signal range 0–99.
    """
```

All models evaluated consistently using this function.

---

## Models Compared

### 1. Linear Regression (Baseline)

```python
LinearRegression()
```

| MAE | RMSE |
|-----|------|
| 0.2112 | 0.2570 |

> Straight line fit — poor for non-linear data.

---

### 2. Polynomial Regression (degree=6)

```python
make_pipeline(PolynomialFeatures(degree=6), LinearRegression())
```

| MAE | RMSE |
|-----|------|
| 0.1197 | 0.1381 |

> Big improvement over linear — captures curve shape well.

---

### 3. K-Nearest Neighbors Regressor (k=30)

```python
KNeighborsRegressor(n_neighbors=30)
```

| MAE | RMSE |
|-----|------|
| 0.1336 | 0.1595 |

> Smooth local averaging — decent but slightly behind polynomial.

---

### 4. Decision Tree Regressor

```python
DecisionTreeRegressor()
```

| MAE | RMSE |
|-----|------|
| 0.1188 | 0.1523 |

> Flexible but prone to overfitting without pruning.

---

### 5. SVR + GridSearchCV ✅ Best Model

```python
SVR()
param_grid = {
    'C':     [0.01, 0.1, 1, 5, 10, 100, 1000],
    'gamma': ['auto', 'scale']
}
GridSearchCV(svr, param_grid, cv=5)
```

| MAE | RMSE |
|-----|------|
| **0.1085** | **0.1265** |

> Lowest error across all models — best generalization.

---

### 6. Random Forest Regressor (n=10)

```python
RandomForestRegressor(n_estimators=10)
```

| MAE | RMSE |
|-----|------|
| 0.1114 | 0.1472 |

> Strong ensemble — close second to SVR.

---

### 7. Gradient Boosting Regressor

```python
GradientBoostingRegressor()
```

| MAE | RMSE |
|-----|------|
| 0.1132 | 0.1329 |

> Sequential boosting — near SVR performance.

---

### 8. AdaBoost Regressor

```python
AdaBoostRegressor()
```

| MAE | RMSE |
|-----|------|
| 0.1141 | 0.1319 |

> Similar to Gradient Boosting — solid performance.

---

## Model Comparison Summary

| Model | MAE | RMSE |
|-------|-----|------|
| Linear Regression | 0.2112 | 0.2570 |
| KNN (k=30) | 0.1336 | 0.1595 |
| Decision Tree | 0.1188 | 0.1523 |
| Polynomial (d=6) | 0.1197 | 0.1381 |
| Random Forest | 0.1114 | 0.1472 |
| AdaBoost | 0.1141 | 0.1319 |
| Gradient Boosting | 0.1132 | 0.1329 |
| **SVR (tuned)** | **0.1085** | **0.1265** |

---

## Libraries Used

- `numpy`, `pandas` — data handling
- `matplotlib`, `seaborn` — visualization
- `scikit-learn`:
  - `LinearRegression`, `PolynomialFeatures`
  - `KNeighborsRegressor`
  - `DecisionTreeRegressor`
  - `SVR`, `GridSearchCV`
  - `RandomForestRegressor`
  - `GradientBoostingRegressor`, `AdaBoostRegressor`
  - `make_pipeline`, `train_test_split`
  - `mean_absolute_error`, `mean_squared_error`

---

## How to Run

1. Upload `rock_density_xray.csv` to your Google Colab environment
2. Open the notebook in **Google Colab** or **Jupyter Notebook**
3. Run all cells in order

---

## Key Takeaways

> **Best Model:** SVR with GridSearchCV (MAE: 0.1085, RMSE: 0.1265)

> **Lesson 1:** Linear regression fails on non-linear physical data —
> always visualize before choosing a model.

> **Lesson 2:** Hyperparameter tuning with GridSearchCV pushed SVR
> from good to best-in-class.

> **Lesson 3:** Ensemble methods (Random Forest, Gradient Boosting, AdaBoost)
> are strong out-of-the-box with minimal tuning.
