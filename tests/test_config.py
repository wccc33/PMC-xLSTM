# -*- coding: utf-8 -*-
"""Sanity tests for the paper configuration and CLI defaults."""
import unittest


class ConfigTest(unittest.TestCase):
    def test_paper_defaults(self):
        from pmc.config import PaperConfig
        c = PaperConfig(dataset="Production_Data")
        self.assertEqual(c.seed, 42)
        self.assertEqual(c.epochs, 200)
        self.assertEqual(c.hidden_size, 128)
        self.assertEqual(c.batch_size, 64)
        self.assertAlmostEqual(c.lr, 0.001)
        self.assertEqual(c.patience, 25)
        self.assertEqual(c.lam, 0.5)
        self.assertAlmostEqual(c.alpha, 0.001)
        self.assertAlmostEqual(c.beta, 0.3)
        self.assertEqual(c.walk_length, 20)
        self.assertAlmostEqual(c.theta, 0.1)
        self.assertEqual(c.feature_selection, "cfs")
        self.assertEqual(c.encoding, "graph")
        self.assertEqual(c.walk_method, "wse_arw")
        self.assertEqual(c.split_protocol, "paper712")

    def test_cli_defaults_and_overrides(self):
        from pmc.cli import build_parser
        ns = build_parser().parse_args([])
        self.assertEqual(ns.encoding, "graph")
        self.assertEqual(ns.feature_selection, "cfs")
        self.assertEqual(ns.walk_method, "wse_arw")
        ns2 = build_parser(defaults={"encoding": "word2vec"}).parse_args([])
        self.assertEqual(ns2.encoding, "word2vec")


if __name__ == "__main__":
    unittest.main()
