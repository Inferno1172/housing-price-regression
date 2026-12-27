# Housing Price Regression

Supervised regression project that estimates housing prices from property characteristics and location. It compares linear, regularised and ensemble regressors to find a model that generalises well on the provided housing dataset.

**Technologies:** Python, Jupyter Notebook, pandas, NumPy, scikit-learn, Matplotlib, Seaborn  
**Academic module:** AI and Machine Learning (Singapore Polytechnic)

## Approach

- Explore 545 properties across features such as location, floor area, bedrooms, bathrooms, storeys and renovation status.
- Encode categorical variables, create interaction and ratio features, and apply a logarithmic transformation to the price target.
- Split the data into 436 training and 109 testing observations, then compare linear regression, Ridge, Lasso, ElasticNet, random forest and gradient boosting.
- Evaluate models with five-fold cross-validation, learning curves, MAE, RMSE and R².
- Tune an ElasticNet model using ten-fold grid search over regularisation strength and the L1/L2 penalty mix; compare its predictions with a mean-price dummy baseline.

## Results

The notebook's recorded tuned ElasticNet results are:

| Metric | Recorded value |
| --- | ---: |
| Cross-validation R² (log-price scale) | 0.548 |
| Test R² (log-price scale) | 0.557 |
| Test R² (price scale) | 0.516 |
| Test MAE (price scale) | $115,536.03 |
| Test RMSE (price scale) | $156,386.62 |

The dummy baseline's reported test R² is -0.005 on the log-price scale. The model captures some variation in the supplied dataset, but the relatively small sample and substantial prediction error limit its suitability as a real-world valuation tool.

## Repository structure

- `housing-price-regression.ipynb` — data analysis, feature engineering, regression and evaluation.
- `datasets/housing_price_data.csv` — property records.
- `datasets/metadata.txt` — dataset field descriptions.

## Getting started

Clone the repository and run from its root:

```bash
python -m pip install jupyter pandas numpy scikit-learn matplotlib seaborn
python -m jupyter notebook housing-price-regression.ipynb
```

Run the notebook cells in order. The dataset is included. The grid search may take time depending on the hardware.
