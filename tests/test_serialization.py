import json
import math

import torch

from gnn_trajgan.utils.serialization import json_safe


def test_json_safe_removes_nonstandard_numbers():
    value = json_safe({"infinity": math.inf, "nan": math.nan, "tensor": torch.tensor([1, 2])})
    assert value["infinity"] is None
    assert value["nan"] is None
    assert json.loads(json.dumps(value))["tensor"] == [1, 2]
