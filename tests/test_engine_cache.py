"""The TensorRT engine cache of scripts/export_trt_poc.py: when an engine is reused and when it is built."""

import argparse
import sys
from pathlib import Path

import pytest
import torch

if not torch.cuda.is_available():  # first: importing torch_tensorrt fails without a GPU
    pytest.skip("needs an NVIDIA GPU", allow_module_level=True)
pytest.importorskip("torch_tensorrt")

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import export_trt_poc as trt  # noqa: E402


class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(8, 8)

    def forward(self, a, b, mask):  # inputs of different roles and two outputs: their order must survive
        x = self.linear(b) + a
        return x.softmax(-1), torch.where(mask, x, x * 2)


def test_engine_cache(tmp_path):
    net = Net().cuda().eval()
    inputs = (torch.rand(2, 8).cuda(), torch.rand(2, 8).cuda(), (torch.rand(2, 8) > 0.5).cuda())
    args = argparse.Namespace(engine_cache=tmp_path, min_block_size=1, optimization_level=3, fp32_acc=False)

    @torch.no_grad()
    def loaded() -> bool:
        engine, detail = trt.cached_dynamo(trt.Stage("net", net, lambda run: None, []), inputs, args)
        net.to("cuda")
        assert trt.compare(net(*inputs), engine(*inputs))["max_abs_diff"] < 1e-4
        return detail.startswith("loaded")

    assert [loaded(), loaded()] == [False, True]
    net.linear.weight.data += 0.1
    assert [loaded(), loaded()] == [False, True]
    args.optimization_level = 2
    assert not loaded()

    for file in tmp_path.glob("*.engine"):  # a damaged file is built again, not used
        file.write_bytes(file.read_bytes()[:-50])
    assert [loaded(), loaded()] == [False, True]
    assert not list(tmp_path.glob("*.partial"))

    args.engine_cache = None
    assert not loaded()
