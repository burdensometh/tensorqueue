import unittest

from tensorqueue import run_scenario, scenario_from_dict
from tensorqueue.reference import audit


def tensor(name, shape, values=None, dtype="i32"):
    result = {"action": "tensor", "name": name, "shape": shape, "dtype": dtype}
    if values is not None:
        result["values"] = values
    return result


def op(label, opcode, sources, target, attrs=None):
    command = {
        "label": label, "opcode": opcode, "stream": "main",
        "inputs": sources, "output": target,
    }
    if attrs is not None:
        command["attrs"] = attrs
    return {"action": "submit", "command": command}


class KernelProgramTests(unittest.TestCase):
    def _checked(self, actions, outputs):
        scenario = scenario_from_dict({"version": 1, "actions": actions, "outputs": outputs})
        result = run_scenario(scenario)
        report = audit(scenario, result.to_dict())
        self.assertTrue(report.ok, report.to_dict())
        return result

    def test_convolution_padding_and_transpose(self):
        actions = [
            tensor("signal", [3, 1], [1, 2, 3]),
            tensor("weights", [2, 2, 1], [1, 2, 2, 1]),
            tensor("result", [4, 2]),
            tensor("other", [2, 4]),
            op("conv", "convolve1d", ["signal", "weights"], "result", {"padding": 1}),
            op("transpose", "transpose_copy", ["result"], "other", {"first": 0, "second": 1}),
        ]
        outcome = self._checked(actions, ["result", "other"])
        self.assertEqual(outcome.outputs["result"], (2, 1, 5, 4, 8, 7, 3, 6))
        self.assertEqual(outcome.outputs["other"], (2, 5, 8, 3, 1, 4, 7, 6))

    def test_softmax_handles_large_inputs_and_nonterminal_axis(self):
        actions = [
            tensor("data", [3, 2], [10000, -10001, 10001, -10000, 10002, -9999], "f64"),
            tensor("probability", [3, 2], dtype="f64"),
            op("normalize", "softmax", ["data"], "probability", {"axis": 0}),
        ]
        outcome = self._checked(actions, ["probability"])
        values = outcome.outputs["probability"]
        self.assertAlmostEqual(sum(values[::2]), 1.0)
        self.assertAlmostEqual(sum(values[1::2]), 1.0)
        self.assertGreater(values[-1], values[-3])

    def test_gather_invalid_index_and_scatter_order(self):
        actions = [
            tensor("base", [2, 1], [2, 3]),
            tensor("indices", [3], [0, -1, 0]),
            tensor("updates", [3, 1], [5, 6, 7]),
            tensor("output", [2, 1]),
            tensor("bad", [2], [0, 2]),
            tensor("preserve", [2, 1], [80, 90]),
            op("scatter", "scatter_add", ["base", "indices", "updates"], "output"),
            op("invalid-gather", "gather", ["base", "bad"], "preserve"),
        ]
        outcome = self._checked(actions, ["output", "preserve"])
        self.assertEqual(outcome.outputs["output"], (14, 9))
        self.assertEqual(outcome.outputs["preserve"], (80, 90))
        self.assertEqual(outcome.failed, ("invalid-gather",))
