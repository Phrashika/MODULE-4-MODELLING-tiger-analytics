# Market Sales Analysis for Client ABC - ML Modeling (No graphs)
# File: Market_Sales_Analysis_Modeling.py
# Purpose: Build linear regression (OLS) model to predict store sales, perform variable selection,
# address multicollinearity, compute MAPE and other metrics, residual analysis, and save results to Excel.

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from math import sqrt
import warnings
warnings.filterwarnings('ignore')

# ---------- Helper functions ----------

def calculate_vif(df):
    """Calculate VIF for each numeric column in dataframe df (no constant column)."""
    X = df.copy()
    X = sm.add_constant(X)
    vif_data = []
    for i, col in enumerate(X.columns):
        if col == 'const':
            continue
        vif = variance_inflation_factor(X.values, i)
        vif_data.append({'feature': col, 'VIF': vif})
    return pd.DataFrame(vif_data).sort_values('VIF', ascending=False)


def stepwise_selection(X, y,
                       initial_list=[],
                       threshold_in=0.01,
                       threshold_out=0.05,
                       verbose=True):
    """Perform a forward-backward feature selection based on p-values from statsmodels OLS."""
    included = list(initial_list)
    while True:
        changed = False
        excluded = list(set(X.columns) - set(included))
        new_pvals = pd.Series(index=excluded, dtype=float)
        for new_column in excluded:
            model = sm.OLS(y, sm.add_constant(pd.DataFrame(X[included + [new_column]]))).fit()
            new_pvals[new_column] = model.pvalues[new_column]
        if not new_pvals.empty:
            best_pval = new_pvals.min()
            if best_pval < threshold_in:
                best_feature = new_pvals.idxmin()
                included.append(best_feature)
                changed = True
                if verbose:
                    print('Add  {:30} with p-value {:.6f}'.format(best_feature, best_pval))
        model = sm.OLS(y, sm.add_constant(pd.DataFrame(X[included]))).fit()
        pvalues = model.pvalues.iloc[1:]
        worst_pval = pvalues.max() if not pvalues.empty else 0
        if worst_pval > threshold_out:
            worst_feature = pvalues.idxmax()
            included.remove(worst_feature)
            changed = True
            if verbose:
                print('Drop {:30} with p-value {:.6f}'.format(worst_feature, worst_pval))
        if not changed:
            break
    return included


def mean_absolute_percentage_error(y_true, y_pred):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    mask = y_true != 0
    if not mask.any():
        return np.nan
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100

# ---------- Load data ----------

file_path = r'C:\Users\Buvaneswari V\Desktop\Modeling - Module 4 new\Modeling - Module 4\Modeling - Assignments\DS Internship - Modeling - Data.xlsx'
print(f"Loading dataset from: {file_path}")
try:
    df = pd.read_excel(file_path)
except Exception as e:
    raise SystemExit(f"Failed to read Excel file. Error: {e}")

print("\nColumns in the dataset:")
print(df.columns.tolist())
print(f"Number of rows: {df.shape[0]}, Number of columns: {df.shape[1]}")

# ---------- Basic preprocessing ----------
possible_targets = ['sales', 'Sales', 'Sale', 'monthly sales', 'Monthly Sales']
target_col = None
for t in possible_targets:
    if t in df.columns:
        target_col = t
        break
if target_col is None:
    for c in df.columns:
        if 'sale' in str(c).lower():
            target_col = c
            break
if target_col is None:
    raise SystemExit('Target column for sales not found. Please ensure a Sales column exists.')

print(f"\nDetected target column: {target_col}")

df = df.dropna(subset=[target_col]).reset_index(drop=True)

y = df[target_col]
X = df.drop(columns=[target_col])

cat_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
num_cols = X.select_dtypes(include=[np.number]).columns.tolist()

print(f"\nCategorical columns detected: {cat_cols}")
print(f"Numeric columns detected: {num_cols}")

if cat_cols:
    X = pd.get_dummies(X, columns=cat_cols, drop_first=True)

if X.isnull().any().any():
    print('\nFound missing values in features. Filling numeric columns with median.')
    for c in X.columns:
        if X[c].isnull().any():
            if X[c].dtype.kind in 'biufc':
                X[c] = X[c].fillna(X[c].median())
            else:
                X[c] = X[c].fillna(X[c].mode().iloc[0])

X = X.astype(float)

# ---------- Train-test split ----------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"\nTrain rows: {X_train.shape[0]}, Test rows: {X_test.shape[0]}")

# ---------- Multicollinearity check ----------
print('\nInitial VIF calculation (may be slow if many features):')
try:
    vif_df_initial = calculate_vif(X_train)
    print(vif_df_initial.head(20).to_string(index=False))
except Exception as e:
    print('VIF calculation failed or too many features. Skipping detailed VIF. Error:', e)
    vif_df_initial = pd.DataFrame()

# ---------- Stepwise feature selection ----------
print('\nRunning stepwise selection (forward-backward based on p-values)')
selected_features = stepwise_selection(X_train, y_train, verbose=True)
print('\nSelected features:')
print(selected_features)

if not selected_features:
    selected_features = X_train.columns.tolist()
    print('\nStepwise selected no features; falling back to all features')

# ---------- VIF-based reduction ----------
print('\nIterative VIF-based feature elimination (drop features with VIF > 10)')
X_vif = X_train[selected_features].copy()
while True:
    vif_df = calculate_vif(X_vif)
    max_vif = vif_df['VIF'].max()
    if max_vif > 10:
        drop_feature = vif_df.sort_values('VIF', ascending=False)['feature'].iloc[0]
        print(f"Dropping '{drop_feature}' with VIF={max_vif:.2f}")
        X_vif = X_vif.drop(columns=[drop_feature])
    else:
        break

final_features = X_vif.columns.tolist()
print('\nFinal features after VIF reduction:')
print(final_features)

# ---------- Fit final OLS model ----------
X_train_final = sm.add_constant(X_train[final_features])
model = sm.OLS(y_train, X_train_final).fit()
print('\nFinal OLS model summary:')
print(model.summary())

# ---------- Predictions and performance ----------
X_test_final = sm.add_constant(X_test[final_features], has_constant='add')
missing_cols = set(X_train_final.columns) - set(X_test_final.columns)
for c in missing_cols:
    X_test_final[c] = 0.0
X_test_final = X_test_final[X_train_final.columns]

y_pred_test = model.predict(X_test_final)

mape = mean_absolute_percentage_error(y_test, y_pred_test)
mae = mean_absolute_error(y_test, y_pred_test)
rmse = sqrt(mean_squared_error(y_test, y_pred_test))
r2 = r2_score(y_test, y_pred_test)

print('\nModel performance on TEST set:')
print(f"MAPE: {mape:.3f} %")
print(f"MAE: {mae:.3f}")
print(f"RMSE: {rmse:.3f}")
print(f"R-squared: {r2:.4f}")

print('\nOther metrics you might consider:')
print('- Adjusted R-squared')
print('- AIC / BIC')
print('- Cross-validated RMSE')
print('- Median Absolute Error')

# ---------- Residual analysis ----------
print('\nResidual analysis (numerical):')
residuals = y_test - y_pred_test
print(f"Residuals: mean={residuals.mean():.4f}, std={residuals.std():.4f}, min={residuals.min():.4f}, max={residuals.max():.4f}")

abs_pct_error = np.abs((y_test - y_pred_test) / y_test.replace(0, np.nan)) * 100
worst_idx = abs_pct_error.sort_values(ascending=False).index
n_worst = min(10, len(worst_idx))
print(f"\nTop {n_worst} worst-predicted rows (index, actual, predicted, abs_pct_error):")
for idx in worst_idx[:n_worst]:
    print(idx, float(y_test.loc[idx]), float(y_pred_test.loc[idx]), float(abs_pct_error.loc[idx]))

# ---------- Save results ----------
output_path = r'C:\Users\Buvaneswari V\Desktop\Modeling - Module 4 new\Modeling - Module 4\Modeling - Assignments\DS Internship - Modeling - Data.xlsx'
print(f"\nSaving model outputs to: {output_path}")
with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
    coef_df = pd.DataFrame({'coef': model.params, 'pvalue': model.pvalues})
    coef_df.to_excel(writer, sheet_name='model_coefficients')
    if not vif_df_initial.empty:
        vif_df_initial.to_excel(writer, sheet_name='initial_vif', index=False)
    vif_df.to_excel(writer, sheet_name='final_vif', index=False)
    perf_metrics = pd.DataFrame({
        'metric': ['MAPE_percent', 'MAE', 'RMSE', 'R_squared', 'Adj_R_squared', 'AIC', 'BIC'],
        'value': [mape, mae, rmse, r2, model.rsquared_adj, model.aic, model.bic]
    })
    perf_metrics.to_excel(writer, sheet_name='performance_metrics', index=False)
    summary_text = model.summary().as_text()
    pd.DataFrame({'summary': summary_text.splitlines()}).to_excel(writer, sheet_name='model_summary', index=False)
    preds_df = pd.DataFrame({'actual': y_test, 'predicted': y_pred_test, 'residual': residuals})
    preds_df.to_excel(writer, sheet_name='test_predictions')

print('\n✅ Results successfully saved.')

# ---------- Final Summary ----------
print('\n----- ANSWERS (brief) -----')
print('\nQ1. Build a linear regression model to predict sales and identify key drivers:')
print('-> See "model_coefficients" sheet for coefficients and p-values.')
print('\nQ2. What is the MAPE of the regression model? What other metrics can be used?')
print(f"-> MAPE on test set = {mape:.3f} %")
print('-> Other metrics: MAE, RMSE, R-squared, Adjusted R-squared, AIC, BIC, Cross-validated RMSE')
print('\nQ3. Report model performance and model summary in an excel file:')
print(f"-> Results saved to: {output_path}")
print('\nScript finished successfully.')
