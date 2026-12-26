"""Exercise real causal attention with a tiny, random CPU model, offline."""
from pathlib import Path
import sys
import unittest
import inspect
from unittest.mock import patch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
try:
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM
    import reader, sampling, draw, cross, panels
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "Requires local PyTorch and transformers")
class SamplingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(1997)
        cfg = LlamaConfig(vocab_size=64, hidden_size=32, num_attention_heads=4,
                          num_key_value_heads=2, num_hidden_layers=2, intermediate_size=64)
        r = reader.Reader.__new__(reader.Reader)
        r.net = LlamaForCausalLM(cfg).eval().requires_grad_(False)
        r.backbone = r.net.model
        r.param = "cache" if "cache" in inspect.signature(r.backbone.forward).parameters else "past_key_values"
        r.device, r.pad, r.ends, r.depth = torch.device("cpu"), 0, {2, 17}, 2
        r.tok = type("Text", (), {"batch_decode":lambda self,x,**kw: [" ".join(map(str,i)) for i in x]})()
        cls.reader = r
        cls.prompts = [[1, 9], [1, 3, 6, 19, 28], [1, 11, 29]]
        if "config" not in inspect.signature(reader.DynamicCache).parameters:
            class OlderCache(reader.DynamicCache):
                def __init__(self, **kw):
                    super().__init__()
                def batch_select_indices(self, indices):
                    self.reorder_cache(indices)
            cls.compat = patch.object(reader, "DynamicCache", OlderCache)
            cls.compat.start()
            cls.addClassCleanup(cls.compat.stop)

    def test_exhaustive_cross_scoring(self):
        candidates = [[[7], [5, 4], [3, 2, 1, 17]], [[7, 5, 14]], [[2], [1, 33]]]
        batched = sampling.score_pool(self.reader, self.prompts, candidates)
        for row, texts, scores in zip(self.prompts, candidates, batched):
            for answer, score in zip(texts, scores):
                single = sampling.reference_log_probability(self.reader, row, answer)
                self.assertAlmostEqual(score, single, places=4)

    def test_sampling_reproducible(self):
        for n in (5, [1, 3, 5]):
            a, cost = sampling.sample(self.reader, self.prompts, n, 1., 77, limit=9)
            b, _ = sampling.sample(self.reader, self.prompts, n, 1., 77, limit=9)
            c, _ = sampling.sample(self.reader, self.prompts, n, 1., 78, limit=9)
            self.assertEqual(a,b)
            self.assertNotEqual(b,c)
            self.assertGreater(cost, 3)
            self.assertEqual([len(j) for j in a], [5]*3 if n == 5 else n)
            for row in a:
                for sample in row:
                    self.assertFalse(set(sample["tokens"]) & self.reader.ends)
                    self.assertEqual(sample["capped"], len(sample["tokens"]) == 9)
                    self.assertEqual(sample["capped"], sample["eos"] == -1)

    def test_bf16_roundtrip(self):
        x = torch.rand((30,64)).to(torch.bfloat16)
        np.testing.assert_array_equal(x.float().numpy(),
                                      reader.decode_vectors(reader.save_vectors({16:x})["L16"]))

    def test_candidates_are_not_omitted(self):
        index = {"pid": {"generated": ["a.0","a.1","a.2","a.3","b.0"], "given":["a.0","b.0"]}}
        contexts = {k: [{"content":k[0]}] for k in index["pid"]["generated"]}
        replies = {m:{k:[m+"_"+k]*10 for k in contexts} for m in cross.MEMBERS}
        jobs, libraries, cells = cross.assemble(index, contexts, replies)
        self.assertEqual(len(jobs), 2)
        self.assertEqual(len(jobs["a"][1]), 10)
        self.assertEqual(len(jobs["b"][1]), 10)
        self.assertEqual(cells, 5*10+2*4)
        self.assertEqual(np.array(libraries["pid"]["generated"]["draws"]).shape,(2,5,10))

    @unittest.skipUnless((ROOT / "build/panels/smoke/plan.json").is_file(), "Build timing panel first")
    def test_panel_input_firewall(self):
        inputs, offered = panels.inputs("smoke"), panels.inputs("smoke",supplied=True)
        self.assertEqual(set(inputs),set(offered))
        self.assertEqual(len(inputs), 36)
        mapping, representatives = draw.intent_projection(inputs)
        proposed = {k:{"intents":["A"]*5} for k in representatives}
        indexes, calls = draw.conditional_calls(inputs,offered,proposed,mapping)
        self.assertTrue(all(len(set(t["generated"])) == 5 for t in indexes.values()))
        self.assertEqual(sum(cross.public_menu(chat) is not None for chat in inputs.values()),16)
        for branch in calls.values():
            for turn in branch:
                self.assertEqual(set(turn), {"role", "content"})


if __name__ == "__main__":
    unittest.main()
