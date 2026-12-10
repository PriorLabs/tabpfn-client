---
name: tabpfn-client
description: Use tabpfn-client (hosted TabPFNClassifier / TabPFNRegressor, run on Prior Labs servers) to make predictions on tabular data. Covers the token and the data notice, model choice and limits, raw-data input with categorical columns, large datasets, fast prediction and cost, thinking mode, saving fits and SHAP values. Read this before writing any code that imports tabpfn_client.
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

Source of truth: this file states rules. For reference documentation (every
argument, limit, default and price), use the Prior Labs documentation first,
through the docs MCP server (`https://docs.priorlabs.ai/mcp`) or the
[tabpfn-client reference](https://docs.priorlabs.ai/api-reference/python/tabpfn-client/overview.md).
Limits also come from the server at run time (section 3). The docstrings of
the installed package are the fallback when the docs do not answer. You may
only have the installed package, not the source, so read them from Python:

```python
import inspect
from tabpfn_client import TabPFNClassifier

print(inspect.signature(TabPFNClassifier))  # every constructor argument
print(TabPFNClassifier.__init__.__doc__)    # what each argument does
help(TabPFNClassifier.predict)              # same for any method or function
```

Do not copy numbers from memory.

## 1. Token, data and terms

- **Tell the user that the data is processed on Prior Labs servers.** `fit`
  and `predict` send the rows to the Prior Labs API. Say this once, before the
  first call; they already accepted it with the Prior Labs terms of use. What
  to know (details on the
  [security page](https://docs.priorlabs.ai/api/security.md)):
  - data is encrypted in transit (TLS) and at rest, and each account's data
    is isolated: it is not shared between customers;
  - TabPFN models are trained only on synthetic data;
  - if the user does not want their data to be used to improve Prior Labs
    models, they can turn this off in their
    [account settings](https://platform.priorlabs.ai/account/settings);
  - `UserDataClient` lists and deletes the data the user uploaded (see the
    end of this section).

  Upload only data the user has the right to share, following their
  organisation's rules.
- **The token.** `fit` raises a `RuntimeError` with the steps when no token is
  set; it never prompts. The user creates the Prior Labs account; you do not.
  Once the account exists, you may get the token yourself:
  - create an API key at https://platform.priorlabs.ai/account/api-keys
    (needs access to the user's logged-in browser), then set `TABPFN_TOKEN`
    in the environment, or in a `.env` file the code loads and git ignores;
  - or run `interactive_login()`: it opens the browser login, the user signs
    in there, and the token is cached for later runs. It needs an interactive
    terminal and raises `InteractiveLoginError` without one (the usual case in
    an agent's shell).

  If neither works, ask the user to create the key and set `TABPFN_TOKEN`.
- **Never**: create an account for the user, type or store their password,
  write a fake token, hard-code a token in code or notebooks, print or log the
  token (`get_access_token()`), or commit a `.env` file.
- Use of the API is under the Prior Labs
  [terms and conditions](https://priorlabs.ai/general-terms-and-conditions).
  For production use or questions about the terms, point the user to
  https://priorlabs.ai/contact. Do not decide this for them.
- `UserDataClient` lists and deletes the data the user uploaded
  ([user data](https://docs.priorlabs.ai/api-reference/python/tabpfn-client/user-data.md)).
  Deleting it also deletes the fits that use it, so ask first.

## 2. Install and cost

- `pip install --upgrade tabpfn-client` (latest release). Python 3.10+. No
  GPU is needed: the model runs on the server.
- **Free tier and licence.** The free tier of the API may be used for
  commercial purposes, within the Prior Labs
  [terms of service](https://priorlabs.ai/general-terms-and-conditions) and
  [acceptable use policy](https://priorlabs.ai/aup) (see the FAQ on the
  [pricing page](https://priorlabs.ai/pricing)). This is true for the hosted
  API only: the open TabPFN weights used by the local package have a
  non-commercial licence, and commercial on-premise or private cloud use needs
  a licence from Prior Labs. These official policies are the reference: do not
  interpret them for the user, point them to the pages.
- **Every request costs credits from the user's quota**, and the cost grows
  with rows and columns. Before a large job (many rows, many repeated fits,
  cross-validation loops, SHAP, thinking mode), estimate it and tell the user:

  ```python
  from tabpfn_client import estimate_cost

  quote = estimate_cost(X_train, X_test)  # sends only the shapes, costs nothing
  print(quote.estimated_cost)
  ```

  `get_api_usage()` shows what is left. There is a daily and a monthly budget,
  and each resets on its own schedule
  ([usage and costs](https://docs.priorlabs.ai/api/metering.md)).
- If the work needs more than the budget, the user can ask for higher limits
  with the limit increase form on the
  [Usage page](https://platform.priorlabs.ai/account/usage) of the platform.
  Tell them about it; do not split the work to get around the limits.
- Do not run the same fit again and again "to check": save it (section 8).
- Only if the user asks for on-premise or offline use: the local
  [`tabpfn`](https://github.com/PriorLabs/TabPFN) package runs the model on
  their own GPU, under its own licence (see above). Tell them before they
  switch:
  - the model versions differ: the API and this client serve TabPFN v4; the
    local package runs models up to TabPFN-3.5;
  - the limits differ too: see the
    [models page](https://docs.priorlabs.ai/models) for the limits of each
    version;
  - the local package downloads the weights only after the user accepts the
    model licence. The user does this themselves, on the
    [licences page](https://platform.priorlabs.ai/account/licenses) of the
    platform. You do not accept it for them.

## 3. Model choice and limits

- `TabPFNClassifier()` / `TabPFNRegressor()` let the server pick the current
  default model. Keep the default unless the user asks for another one.
- Other versions: `TabPFNClassifier.create_default_for_version(...)` with a
  `ModelVersion`. To list the versions and the accepted `model_path` names:

  ```python
  from tabpfn_client import TabPFNClassifier
  from tabpfn_client.constants import ModelVersion

  print([version.value for version in ModelVersion])
  print(TabPFNClassifier.list_available_models())
  ```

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
  categorical columns** with `categorical_features_indices`: the 0-based
  positions of the columns in the `X` given to `fit`. Build the positions from
  the column names (as below), not by counting by hand. List the columns there
  even if they already have the pandas `category` dtype.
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
- `predict` needs the same columns as `fit`.
- `categorical_features_indices` holds positions, so it depends on the column
  order. If you add, remove or reorder columns after creating the estimator,
  build the positions again from the names and set
  `model.categorical_features_indices` before `fit`.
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

  The accepted keys of `inference_config` are in the
  [configuration reference](https://docs.priorlabs.ai/api-reference/python/tabpfn-client/configuration.md).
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
  [thinking mode](https://docs.priorlabs.ai/capabilities/thinking-mode.md) in
  the docs.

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
  `tabpfn_client.foundry`
  ([backends](https://docs.priorlabs.ai/api-reference/python/tabpfn-client/backends/hosted.md)), with the user's own cloud credentials and
  no Prior Labs token.
- Environment variables: the fields of the `Options` class. To list them:
  `from tabpfn_client.options import Options`, then
  `print(Options.model_fields)`.
- Reference pages for every class and function (configuration, prediction,
  persistence, exceptions, SHAP, backends): the docs MCP server
  (`https://docs.priorlabs.ai/mcp`) or the
  [tabpfn-client reference](https://docs.priorlabs.ai/api-reference/python/tabpfn-client/overview.md).

## Checklist before you run tabpfn-client code

- [ ] The user was told that the data is processed on Prior Labs servers.
- [ ] The user created the account; the token is in `TABPFN_TOKEN` or a
      git-ignored `.env`, never in the code or the logs.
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
