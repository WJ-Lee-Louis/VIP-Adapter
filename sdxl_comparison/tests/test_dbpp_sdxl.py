"""Offline checks with the repository's local DreamBench++ records."""
import unittest
from unittest.mock import Mock

from sdxl_comparison import modal_app as d


class Comparison(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pairs = d.prepare()

    def test_splits(self):
        for m in d.METHODS:
            group = d.split(m, self.pairs)
            self.assertEqual(len(group), 180 if m in d.STYLE else 1170)
            self.assertEqual(len({r["reference_id"] for r, _ in group}), len(group)//9)
            self.assertTrue(all(("/style/" in r["reference_id"]) == (m in d.STYLE) for r, _ in group))

    def test_arguments(self):
        for m in d.METHODS:
            cfg = d.settings(m)
            model = Mock()
            model.tokenizer.tokenize = str.split
            model.generate.return_value = ["png"]
            row = dict(target_prompt="a red fox running", identity_term="red fox")
            image = Mock()
            _, diag = d.render(model, cfg, row, image)
            kwargs = model.generate.call_args.kwargs
            self.assertEqual(kwargs["prompt"], row["target_prompt"])
            self.assertEqual(kwargs["seed"], 42)
            self.assertEqual(kwargs["scale"], .6 if m == "ip-plus" else 1.)
            self.assertEqual(kwargs["num_inference_steps"], 30 if m in d.STYLE else 50)
            self.assertEqual("subjects" in kwargs, m == "conceptrol")
            if m == "maskst":
                image.resize.assert_called_once_with((256, 256))
                self.assertEqual(kwargs["neg_content_name"], [d.CONTENT])
                self.assertTrue(kwargs["less_condition"])
                self.assertEqual(kwargs["theta"], .8)
            if m == "conceptrol":
                self.assertEqual(kwargs["subjects"], ["red fox"])
                self.assertEqual(diag["token_span"], [2, 4])

    def test_span_rejects_wrong_first_endpoint(self):
        tokenizer = Mock()
        tokenizer.tokenize = str.split
        with self.assertRaises(ValueError):
            d.span(tokenizer, dict(case_id="example", target_prompt="fox beside red fox", identity_term="red fox"))

    def test_budget(self):
        for seconds in (20, 25):
            states = [dict(method=m, elapsed=90+d.PILOT*seconds, seconds_per_image=seconds)
                      for m in d.METHODS]
            self.assertEqual(d.estimate(states, self.pairs)[2] <= 22, seconds == 20)


if __name__ == "__main__":
    unittest.main()
