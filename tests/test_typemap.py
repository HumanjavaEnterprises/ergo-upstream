# SPDX-License-Identifier: MIT
"""The committed recipe is exactly what make-typemap.py writes for Ergo's shapes (no model files needed)."""
import json, os, subprocess, sys, tempfile, unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ERGO = {"hidden_size": 8192, "num_hidden_layers": 64, "num_experts": 256, "head_dim": 128,
        "num_attention_heads": 64, "num_key_value_heads": 8, "moe_intermediate_size": 4096,
        "shared_intermediate_size": 8192, "first_dense_intermediate_size": 32768, "vocab_size": 262144,
        "num_dense_blocks": 1}


class TypeMap(unittest.TestCase):
    def run_tool(self, *extra):
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump(ERGO, f)
        try:
            return subprocess.run([sys.executable, os.path.join(ROOT, "build/tools/make-typemap.py"), f.name, *extra],
                                  capture_output=True, text=True, check=True)
        finally:
            os.unlink(f.name)

    def test_recipe_matches_tool(self):
        r = self.run_tool()
        self.assertEqual(r.stdout, open(os.path.join(ROOT, "build/recipes/ergo-onecard-typemap.txt")).read())
        self.assertIn("total 265.4 GiB", r.stderr)

    def test_every_line_anchored(self):
        for line in self.run_tool().stdout.splitlines():
            self.assertTrue(line.startswith("^") and "$=" in line, line)

    def test_boost_layers(self):
        out = self.run_tool().stdout
        self.assertIn(r"^blk\.1\.ffn_up_exps\.weight$=iq2_xxs", out)
        self.assertIn(r"^blk\.30\.ffn_up_exps\.weight$=iq1_m", out)
        self.assertIn(r"^blk\.63\.ffn_up_exps\.weight$=iq2_xxs", out)


if __name__ == "__main__":
    unittest.main()
