#  Copyright (c) Prior Labs GmbH 2026.
#  Licensed under the Apache License, Version 2.0
"""Client for TabPFN deployed in SAP AI Core's generative AI hub.

from tabpfn_client.sap_ai_core import TabPFNClassifier, TabPFNRegressor
"""

from tabpfn_client.sap_ai_core.auth import SAPAICoreAuth
from tabpfn_client.sap_ai_core.estimator import TabPFNClassifier, TabPFNRegressor


__all__ = ["SAPAICoreAuth", "TabPFNClassifier", "TabPFNRegressor"]
