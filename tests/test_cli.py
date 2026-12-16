from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest

from aks import Kernel, input_tensor
from aks.__main__ import main


class CLITests(unittest.TestCase):
    def test_target(self):
        output = io.StringIO()
        with redirect_stdout(output): main(["target"])
        target = json.loads(output.getvalue())
        self.assertTrue(target["triple"])
        self.assertIsInstance(target["features"], list)

    def test_emit_with_binding(self):
        a = input_tensor("a", ("N",))
        kernel = Kernel("cli", a * 2 + 1)
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "input.json"
            output = Path(directory) / "output.ll"
            source.write_text(kernel.to_json(), encoding="utf-8")
            main(["emit", str(source), "--bindings", '{"N":7}', "--output", str(output)])
            self.assertIn("@aks_kernel", output.read_text())
            self.assertIn("icmp slt i64", output.read_text())


if __name__ == "__main__": unittest.main()
