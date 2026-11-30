---
name: tabpfn-client
description: Use tabpfn-client (hosted TabPFNClassifier / TabPFNRegressor, run on Prior Labs servers) to make predictions on tabular data. Covers the token and data consent, model choice and limits, raw-data input with categorical columns, large datasets, fast prediction and cost, thinking mode, saving fits and SHAP values. Read this before writing any code that imports tabpfn_client.
---

# Using tabpfn-client

TabPFN is a pretrained model for tabular classification and regression.
`tabpfn-client` runs it on Prior Labs servers: `fit` uploads the training rows,
and `predict` sends the test rows and returns the predictions. It has a
scikit-learn interface, and the constructor and `predict` arguments follow the
local [`tabpfn`](https://github.com/PriorLabs/TabPFN) package. The local
package has its own guide (its `SKILL.md`); the rules here are the same where
the two packages behave the same.

This file is for agents that *use* tabpfn-client. If you are changing this
repository, read [`CLAUDE.md`](CLAUDE.md) instead.

Source of truth: this file states rules and points to code. Numbers (limits,
defaults, prices) live on the server and in the docstrings of
[`estimator.py`](src/tabpfn_client/estimator.py) and the [README](README.md).
Read them there, do not copy them from memory. The Prior Labs documentation is
also good to check, through the docs MCP server (`https://docs.priorlabs.ai/mcp`).

## 1. Token, data and terms: the human decides

- **The data leaves the machine.** `fit` and `predict` upload the rows to
  Prior Labs servers. Before the first call, tell the user and get their
  agreement. Do not upload data they have no right to share, and avoid
  sensitive, confidential or personal data (anonymise or pseudonymise first,
  following their organisation's rules). The servers are safe; the
  [security page](https://docs.priorlabs.ai/api/security.md) has the details
  (encryption, isolation, access control).
- **Getting a token is the human's job.** `fit` raises a `RuntimeError` with
  the steps when no token is set; it never prompts. Stop and ask the user to:
  1. create an API key at https://platform.priorlabs.ai/account/api-keys,
  2. set `TABPFN_TOKEN` in the environment (or a `.env` file the code loads).
- `interactive_login()` asks for input in the terminal (browser login, or an
  account created with email and password). Only the user runs it, and only if
  they want to.
- **Never**: create an account for the user, type a password, write a fake
  token, hard-code a token in code or notebooks, print or log the token
  (`get_access_token()`), or commit a `.env` file. If the user cannot get a
  token, tell them and stop.
- Use of the API is under the Prior Labs
  [terms and conditions](https://priorlabs.ai/general-terms-and-conditions).
  For production use or questions about the terms, point the user to
  https://priorlabs.ai/pricing or sales@priorlabs.ai. Do not decide this for
  them.
- `UserDataClient` lists and deletes the data the user uploaded (README
  "Access/Delete Data"). Deleting it also deletes the fits that use it, so ask
  first.

## 2. Install and cost

- `pip install --upgrade tabpfn-client` (latest release). Python 3.10+. No
  GPU is needed: the model runs on the server.
- **Every request costs credits from the user's quota**, and the cost grows
  with rows and columns. Before a large job (many rows, many repeated fits,
  cross-validation loops, SHAP, thinking mode), estimate it and tell the user:

  ```python
  from tabpfn_client import estimate_cost

  quote = estimate_cost(X_train, X_test)  # sends only the shapes, costs nothing
  print(quote.estimated_cost)
  ```

  `get_api_usage()` shows what is left. Usage resets daily (README "Usage
  Limits").
- Do not run the same fit again and again "to check": save it (section 8).
- To run the model locally instead (data stays on the machine, needs a GPU),
  use the [`tabpfn`](https://github.com/PriorLabs/TabPFN) package.

## 3. Model choice and limits

- `TabPFNClassifier()` / `TabPFNRegressor()` let the server pick the current
  default model. Keep the default unless the user asks for another one.
- Other versions: `TabPFNClassifier.create_default_for_version(ModelVersion.X)`
  with `from tabpfn_client.constants import ModelVersion`. The versions are the
  `ModelVersion` enum in [`api_models.py`](src/tabpfn_client/api_models.py);
  `list_available_models()` gives the accepted `model_path` names.
- Limits (rows, columns, cells, classes) are set **by the server, per model**.
  The client checks them before it uploads and raises a `ValueError` that names
  the limit. To read them:

  ```python
  from tabpfn_client.client import ServiceClient

  settings = ServiceClient.get_settings()
  print(settings.default_model_version)
  print(settings.model_limits[settings.default_model_version])
  ```

  Never invent a row limit and never cut the data to fit an imagined one.

## 4. Input data: pass raw data, flag categoricals

- Pass a pandas `DataFrame` with the raw columns. The server handles missing
  values, strings, dates and text itself. Do **not** scale, impute, one-hot
  encode or remove outliers.
- **Never turn categorical columns into integer codes passed as numbers**
  (`LabelEncoder`, `OrdinalEncoder`, `.cat.codes`, `factorize`, ...). The model
  then reads them as ordered quantities. Keep the raw values and **declare the
  categorical columns** with `categorical_features_indices` (0-based positions
  in the `X` given to `fit`). A pandas `category` dtype column counts as
  declared too.
- Columns that hold numbers but mean categories (store id, zip code, product
  code) must also be declared, with their raw values.

```python
import pandas as pd
from tabpfn_client import TabPFNClassifier

X_train = pd.DataFrame({
    "age": [34, 51, 29, 46],
    "income": [42_000.0, None, 31_500.0, 58_000.0],  # missing value: keep it
    "city": ["Berlin", "Paris", "Berlin", "Rome"],     # string category
    "store_id": [101, 205, 101, 330],                  # numeric code, still a category
})
y_train = [0, 1, 0, 1]

cat_cols = ["city", "store_id"]
clf = TabPFNClassifier(
    categorical_features_indices=[X_train.columns.get_loc(c) for c in cat_cols],
)
clf.fit(X_train, y_train)
proba = clf.predict_proba(X_test)  # X_test: same columns, same order
```

- Same for `TabPFNRegressor`.
- Use the same column order in `fit` and `predict`. If you change the columns
  after creating the estimator, set `model.categorical_features_indices` again
  before `fit`.
- Grouped rows (several rows per patient, customer, ...): see `group_col` in
  the constructor docstring.

## 5. Large datasets: native subsampling only

- First fit on **all** training rows if they are within the server limit
  (section 3).
- If the training data is above the limit, use TabPFN's own per-estimator
  subsampling. Each estimator then sees a different subsample, so the ensemble
  still covers the data. The full table is still uploaded, so it must stay
  within the upload limit (`train_set_max_upload_cells`):

  ```python
  TabPFNRegressor(inference_config={"SUBSAMPLE_SAMPLES": n_rows_per_estimator})
  ```

  The keys of `inference_config` are those of `InferenceConfig` in the
  [`tabpfn`](https://github.com/PriorLabs/TabPFN) package.
- **Never write your own sampler**: no `df.sample(...)` before `fit`, no loop
  that fits one model per random chunk and averages, no manual partitions.

## 6. Prediction speed and requests

- Fit once. Pass the **whole test set in one `predict` call**. Predicting row
  by row sends one request per row: it is many times slower and costs more.
- Split the test set only when `predict` raises the `ValueError` that asks for
  it (too many test rows or cells for one request), into parts within the
  limit it names. A regressor's `output_type="full"` is split by the client
  itself.
- If you predict several times against the same training data, use
  `fit_mode="fit_with_cache"`. Later predictions skip the fit on the server.
  It does not work with thinking mode.
- Cross-validation: use `model.cross_val_predict(X, y, cv=...)`. The server
  runs every fold in one job; do not write a loop of `fit` / `predict` per
  fold.
- Long jobs: `submit_fit()` / `wait_for_fit()` and `submit_predict()` /
  `wait_for_predict()` return at once and wait later; save the model in
  between (section 8) so a crash or a closed notebook does not lose the work.
  `api_mode` chooses between one open request and a background job; keep its
  default.
- Regression outputs: `predict(X, output_type=...)` gives `"mean"`,
  `"median"`, `"mode"`, `"quantiles"` (with `quantiles=[...]`), `"main"` or
  `"full"`. Choose the one that matches the user's metric (for example
  `"median"` for MAE).
- Nonnegative targets with many exact zeros (claims, demand): consider
  `TabPFNRegressor(presets="zero_inflated")`.
- `get_timings()` tells how long the server spent on each stage, including
  queue time.

## 7. Thinking mode (optional, slower, separate budget)

- `thinking_mode=True` (or `thinking_effort=...`) spends extra compute during
  `fit` and often gives better predictions. A fit can take several minutes.
- It has its own, smaller daily budget, and not every effort level is open to
  every account. Ask the user before you use it, and save the fitted model
  (section 8) so it is not fitted again.
- Set `thinking_metric` to the user's metric. `time_col` and `group_time_col`
  only work in thinking mode. Version support and the full list of metrics:
  README "Thinking Mode" and the constructor docstring.

## 8. Saving, errors, SHAP values, more

- A fit lives on the server. `model.save_model("model.json")` writes a small
  record without the training data, and `TabPFNClassifier.load_model(...)`
  predicts with the same fit in a later run, with the same account. If the fit
  is gone, `predict` raises `FittedModelNotFoundError`: fit again.
- Errors: `FitFailedError` / `PredictFailedError` / `CrossValidateFailedError`
  mean the server ran the job and it failed. Read the message; do not retry
  the same request in a loop. `RefitRequiredError` means: call `fit` again.
  A `TimeoutError` while waiting leaves the job pending on the model: call
  `wait_for_fit()` / `wait_for_predict()` instead of starting it again.
- **SHAP values: use `tabpfn_client.explain.permutation_shap`.** It puts the
  masked rows of many explained rows into each request. Do not wrap a client
  model in `shap.Explainer`, `shap.PermutationExplainer` or
  `shap.KernelExplainer`: they send at least one request per explained row,
  which is slow and costly.

  ```python
  from tabpfn_client import TabPFNClassifier
  from tabpfn_client.explain import permutation_shap

  clf = TabPFNClassifier().fit(X_train, y_train)  # default fit_mode
  explanation = permutation_shap(
      clf.predict_proba,     # or regressor.predict
      X_test.iloc[:100],     # the rows to explain
      background=X_train,    # same columns and dtypes as X
      random_state=0,
  )
  explanation.values       # (rows, features, classes) for predict_proba
  shap_exp = explanation.to_shap()  # shap.Explanation, for the shap plots
  ```

  - The cost grows with `n_background`, `n_permutations`, the number of
    features and the number of explained rows (the docstring gives the
    count). Start with the defaults and a small `X`; estimate the cost before a
    large run.
  - Pass the training data as `background`; it samples `n_background` rows from
    it. It must have the same columns and dtypes as `X`.
  - Use a model fitted with the default `fit_mode`: with `fit_with_cache`,
    requests are smaller and it runs slower (it warns).
  - `to_shap()` and the shap plots need `pip install shap`.
- Plot a regression's predictive distribution:
  `tabpfn_client.visualisation.plot_regression_distribution` with
  `output_type="full"` (`pip install "tabpfn-client[viz]"`).
- AWS SageMaker or Azure AI Foundry endpoints: `tabpfn_client.sagemaker` /
  `tabpfn_client.foundry` (README), with the user's own cloud credentials and
  no Prior Labs token.
- Environment variables: the `Options` class in
  [`options.py`](src/tabpfn_client/options.py).
- More examples: the Prior Labs docs MCP server (`https://docs.priorlabs.ai/mcp`).

## Checklist before you run tabpfn-client code

- [ ] The user agreed to upload this data; no sensitive data without their
      approval.
- [ ] The user set the token themselves; no token in the code or the logs.
- [ ] Large jobs (many rows, loops, SHAP, thinking mode) are estimated with
      `estimate_cost` and agreed with the user.
- [ ] Raw DataFrame in, no scaling / imputation / one-hot.
- [ ] No categorical column integer-encoded and passed as numeric; all
      categorical columns are in `categorical_features_indices`.
- [ ] No home-made subsampling (`sample(`, per-chunk models); only
      `SUBSAMPLE_SAMPLES` if needed.
- [ ] One `fit`, one `predict` per test set (split only on the client's
      `ValueError`); `cross_val_predict` instead of a fold loop.
- [ ] SHAP with `permutation_shap`, not a `shap` explainer around the model.
- [ ] Expensive fits are saved with `save_model`.
