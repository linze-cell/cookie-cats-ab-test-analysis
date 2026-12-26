"""Regression tests for the pinned Cookie Cats data and the main results.

Run from the project root::

    .\\.venv\\Scripts\\python.exe -m unittest discover -s tests -v

Tests use smaller bootstrap counts where only determinism/plumbing is checked;
the full published results use n_boot=10,000 (see src/run_all.py).
"""

from __future__ import annotations

import unittest

import numpy as np

from src.business_impact import (
    build_power_report,
    translate_retention,
)
from src.gamerounds_tests import analyze_gamerounds
from src.load_data import audit_data, load_data
from src.retention_tests import analyze_retention
from src.stats_tests import (
    bootstrap_diff_proportions,
    chi2_independence,
    cohens_h,
    difference_ci,
    srm_chisquare,
    two_proportion_ztest,
    wilson_interval,
)


class TestDataAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = load_data()
        cls.audit = audit_data(cls.df)

    def test_shape_and_checks(self):
        self.assertEqual(self.df.shape, (90189, 5))
        self.assertTrue(self.audit["all_checks_passed"])
        self.assertEqual(self.audit["duplicates"]["duplicate_userid_rows"], 0)
        self.assertEqual(self.audit["missing_total"], 0)

    def test_group_counts_and_srm(self):
        self.assertEqual(self.audit["version"]["counts"], {"gate_30": 44700, "gate_40": 45489})
        srm = self.audit["srm"]
        self.assertAlmostEqual(srm["chi2"], 6.9024049496058275, places=10)
        self.assertAlmostEqual(srm["p_value"], 0.008607987810836262, places=12)
        self.assertEqual(srm["dof"], 1)
        self.assertAlmostEqual(srm["cohens_w"], 0.008748295246648705, places=12)
        self.assertEqual(len(srm["standardized_residuals"]), 2)
        # both observed allocation-share Wilson CIs exclude 0.5
        for key in ("gate_30", "gate_40"):
            ci = srm["share_wilson_95ci_by_group"][key]
            self.assertFalse(ci["lower"] <= 0.5 <= ci["upper"])


class TestStatPrimitives(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = load_data()
        cls.ret = analyze_retention(cls.df, n_boot=2000, seed=42)

    def test_srm_function(self):
        r = srm_chisquare([44700, 45489])
        self.assertAlmostEqual(r["p_value"], 0.008607987810836262, places=12)

    def test_wilson_interval(self):
        r = wilson_interval(20034, 44700)
        self.assertLess(r["lower"], r["rate"])
        self.assertLess(r["rate"], r["upper"])
        self.assertAlmostEqual(r["lower"] * 100, 44.3582365, places=5)
        self.assertAlmostEqual(r["upper"] * 100, 45.2802378, places=5)

    def test_z_and_chi_square_cross_check(self):
        z = two_proportion_ztest([20034, 20119], [44700, 45489])
        chi = chi2_independence([[24666, 20034], [25370, 20119]], correction=False)
        self.assertAlmostEqual(z["z"], 1.7840862248, places=8)
        self.assertAlmostEqual(z["p_value"], 0.0744096553, places=9)
        self.assertAlmostEqual(z["z"] ** 2, chi["chi2"], places=8)
        self.assertAlmostEqual(z["p_value"], chi["p_value"], places=9)

    def test_effect_sizes_and_ci(self):
        h = cohens_h(0.18200004396667327, 0.19020134228187918)
        self.assertAlmostEqual(h["cohens_h"], -0.021074001016365917, places=10)
        self.assertEqual(h["magnitude"], "negligible")
        ci = difference_ci(8279, 45489, 8502, 44700, method="wald")
        self.assertLess(ci["upper"], 0)
        self.assertAlmostEqual(ci["lower_pp"], -1.3281552419, places=7)
        self.assertAlmostEqual(ci["upper_pp"], -0.3121044212, places=7)

    def test_bootstrap_deterministic(self):
        a = bootstrap_diff_proportions(8279, 45489, 8502, 44700, n_boot=1000, return_draws=True)
        b = bootstrap_diff_proportions(8279, 45489, 8502, 44700, n_boot=1000, return_draws=True)
        self.assertTrue(np.array_equal(a["draws"], b["draws"]))
        self.assertEqual(a["draws"].size, 1000)
        self.assertEqual(a["n_boot"], 1000)

    def test_retention_headline_results(self):
        r1 = self.ret["outcomes"]["retention_1"]
        r7 = self.ret["outcomes"]["retention_7"]
        self.assertAlmostEqual(r1["z_test"]["p_value"], 0.0744096553, places=8)
        self.assertAlmostEqual(r7["z_test"]["p_value"], 0.00155424998, places=10)
        self.assertFalse(r1["bonferroni"]["reject_h0"])
        self.assertTrue(r7["bonferroni"]["reject_h0"])
        self.assertAlmostEqual(self.ret["bonferroni"]["alpha_per_test"], 0.025)
        self.assertLess(r7["effect"]["diff_pp"], 0)
        self.assertTrue(r7["all_consistency_checks_passed"])
        self.assertTrue(r1["all_consistency_checks_passed"])


class TestGameroundsAndBusiness(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = load_data()
        cls.res = analyze_gamerounds(cls.df, n_boot=400, seed=42)
        cls.ret = analyze_retention(cls.df, n_boot=400, seed=42)

    def test_trim_counts(self):
        pops = self.res["populations"]
        self.assertEqual(pops["excluding_over_1000"]["removed_total"], 116)
        self.assertEqual(pops["trimmed_top_0_5pct_overall"]["removed_total"], 451)
        self.assertEqual(pops["trimmed_top_0_5pct_within_group"]["removed_total"], 451)
        self.assertEqual(pops["exploratory_players_with_gt0_rounds"]["removed_total"], 3994)
        self.assertTrue(self.res["all_consistency_checks_passed"])

    def test_mann_whitney_and_borderline(self):
        full = self.res["populations"]["full"]
        self.assertAlmostEqual(full["mann_whitney"]["p_value"], 0.0502088077, places=9)
        self.assertAlmostEqual(full["mann_whitney"]["rank_biserial"], -0.0075265638, places=9)
        self.assertLess(full["mann_whitney"]["p_value"], 0.051)
        self.assertGreater(full["mann_whitney"]["p_value"], 0.05)
        self.assertLess(self.res["populations"]["excluding_over_1000"]["mann_whitney"]["p_value"], 0.05)

    def test_zero_rounds(self):
        z = self.res["zero_rounds"]
        self.assertEqual(z["groups"]["gate_30"]["zero_count"], 1937)
        self.assertEqual(z["groups"]["gate_40"]["zero_count"], 2057)
        self.assertAlmostEqual(z["z_test"]["p_value"], 0.1685747478, places=8)

    def test_business_translation_and_power(self):
        r7 = translate_retention(self.ret["outcomes"]["retention_7"])
        extra = r7["extra_retained_if_gate30_instead_of_gate40"]
        self.assertAlmostEqual(extra["point"], 820.1298315205913, places=8)
        self.assertAlmostEqual(extra["ci95_wald"][0], 312.104421152628, places=6)
        self.assertAlmostEqual(extra["ci95_wald"][1], 1328.1552418885547, places=6)
        power = build_power_report(self.ret)
        r7p = power["outcomes"]["retention_7"]["by_alpha"]
        self.assertAlmostEqual(r7p["family_alpha_0_05"]["mde_pp"], 0.7268328356, places=7)
        self.assertAlmostEqual(r7p["bonferroni_alpha_0_025"]["mde_pp"], 0.7992441499, places=7)
        self.assertAlmostEqual(r7p["bonferroni_alpha_0_025"]["achieved_power_at_observed_diff"], 0.8219626009, places=7)


if __name__ == "__main__":
    unittest.main()
