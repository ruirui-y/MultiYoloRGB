"""P03-A 数据级输入不变量单元测试；只用合成数组，不加载模型、不读权重。"""
from __future__ import annotations

import unittest

import numpy as np

from p03_depth_intervene import (
    KEYPOINT_COUNT,
    ConditionError,
    FusionConsistencyError,
    InvariantError,
    apply_condition,
    assert_condition_invariants,
    attach_prediction_shifts,
    build_donor_map,
    build_paired_rows,
    build_seed_aggregate,
    build_summary_rows,
    check_fused_outside_equal,
    check_t6_self,
    condition_change_stats,
    depth_abs_diff,
    donor_permutation,
    reconstruct_fused_ch4,
)


def _base(shift: int = 0):
    h, w = 12, 16
    y, x = np.mgrid[0:h, 0:w]
    real = np.clip(40 + 2 * x + y + shift, 0, 255).astype(np.uint8)
    hole = (x < 4) & (y < 4)
    real[hole] = 0
    gen = np.clip(20 + 3 * x + 2 * y + (x + 2 * y) % 5 + shift, 1, 255).astype(np.uint8)
    bgr = np.stack([
        (x + y + shift) % 256,
        (2 * x + y + shift) % 256,
        (x + 2 * y + shift) % 256,
    ], axis=-1).astype(np.uint8)
    rec4 = np.dstack([bgr, real])
    fused = reconstruct_fused_ch4(real, gen)[0]
    return rec4, gen, fused


def _hetero_base():
    """构造 receiver 与 donor 各自拥有独占洞位置的独立五通道样例。"""
    h, w = 12, 16
    y, x = np.mgrid[0:h, 0:w]
    rec_hole = (x < 4) & (y < 4)
    donor_hole = (x >= 12) & (y >= 8)
    real_rec = np.clip(40 + 2 * x + y, 0, 255).astype(np.uint8)
    real_donor = np.clip(70 + x + 2 * y, 0, 255).astype(np.uint8)
    real_rec[rec_hole] = 0
    real_donor[donor_hole] = 0
    gen_rec = np.clip(25 + 3 * x + 2 * y + (x + 2 * y) % 5, 1, 255).astype(np.uint8)
    gen_donor = np.clip(60 + 2 * x + 4 * y + (x + y) % 3, 1, 255).astype(np.uint8)
    bgr_rec = np.stack([
        (x + y) % 256,
        (2 * x + y) % 256,
        (x + 2 * y) % 256,
    ], axis=-1).astype(np.uint8)
    bgr_donor = np.stack([
        (3 * x + y + 7) % 256,
        (x + 3 * y + 11) % 256,
        (2 * x + 2 * y + 19) % 256,
    ], axis=-1).astype(np.uint8)
    rec5 = np.dstack([bgr_rec, real_rec, reconstruct_fused_ch4(real_rec, gen_rec)[0]])
    donor5 = np.dstack([bgr_donor, real_donor, reconstruct_fused_ch4(real_donor, gen_donor)[0]])
    return rec5, donor5, gen_rec, gen_donor


def _per_row(group, seed, kind, condition, offset, receiver, matched, nme):
    row = {
        "group": group,
        "seed": seed,
        "kind": kind,
        "condition": condition,
        "offset": offset,
        "receiver": receiver,
        "donor": "synthetic_donor",
        "matched": bool(matched),
        "nme": float(nme) if matched and nme is not None else None,
        "valid_error_points": KEYPOINT_COUNT,
    }
    for k in range(KEYPOINT_COUNT):
        row[f"k{k}_px"] = 1.0 if matched else None
    return row


def _append_pair(rows, *, group="B", seed=0, kind="best", offset=5,
                 t0_hits, cond_hits, t0_nme=0.10, cond_nme=0.11,
                 receivers=None, include_t0=True):
    if receivers is None:
        receivers = [f"r{i}" for i in range(len(t0_hits))]
    for i, receiver in enumerate(receivers):
        if include_t0:
            rows.append(_per_row(group, seed, kind, "T0", None, receiver, t0_hits[i], t0_nme))
        rows.append(_per_row(group, seed, kind, "T1", offset, receiver, cond_hits[i], cond_nme))


class TestDonorMap(unittest.TestCase):
    def test_offsets_are_permutations_without_self_pairing(self):
        stems = [f"stem_{i:02d}" for i in range(30)]
        rows = build_donor_map(stems)
        self.assertEqual(len(rows), 90)
        for offset in (5, 10, 15):
            sub = [row for row in rows if row["offset"] == offset]
            self.assertEqual(len(sub), 30)
            self.assertEqual({r["receiver_stem"] for r in sub}, set(stems))
            self.assertEqual({r["donor_stem"] for r in sub}, set(stems))
            self.assertTrue(all(r["receiver_stem"] != r["donor_stem"] for r in sub))
            self.assertTrue(all(r["donor_index"] == (r["receiver_index"] + offset) % 30 for r in sub))

    def test_invalid_offsets_and_duplicates_are_rejected(self):
        for n, offset in ((30, 0), (30, 30), (1, 1), (0, 5), (30, -1)):
            with self.subTest(n=n, offset=offset), self.assertRaises(ConditionError):
                donor_permutation(n, offset)
        with self.assertRaises(ConditionError):
            build_donor_map(["a", "a"])


class TestConditions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rec4, cls.gen, cls.fused = _base()
        donor4, cls.donor_gen, donor_fused = _base(shift=30)
        cls.rec5 = np.dstack([cls.rec4, cls.fused])
        cls.donor4 = donor4
        cls.donor5 = np.dstack([donor4, donor_fused])
        cls.hole = cls.rec5[:, :, 3] == 0
        cls.kwargs = {
            "T1": {"donor": cls.donor5}, "T2": {"donor": cls.donor5},
            "T3": {"donor": cls.donor5},
            "T6": {"receiver_gen": cls.gen, "donor_gen": cls.donor_gen},
        }

    def _apply(self, condition, image=None):
        image = self.rec5 if image is None else image
        return apply_condition(image, condition, **self.kwargs.get(condition, {}))

    def test_t0_reuses_input_and_t0r_is_independent_copy(self):
        self.assertIs(self._apply("T0"), self.rec5)
        original = self.rec5.copy()
        out = self._apply("T0-R")
        self.assertTrue(np.array_equal(out, original))
        self.assertFalse(np.shares_memory(out, self.rec5))
        out[0, 0, 0] ^= 255
        self.assertTrue(np.array_equal(self.rec5, original))

    def test_all_conditions_preserve_rgb_and_original(self):
        for condition in ("T0", "T0-R", "T1", "T2", "T3", "T4", "T5", "T6"):
            with self.subTest(condition=condition):
                original = self.rec5.copy()
                out = self._apply(condition)
                self.assertTrue(np.array_equal(out[:, :, :3], original[:, :, :3]))
                self.assertTrue(np.array_equal(self.rec5, original))
                assert_condition_invariants(original, out, condition,
                                            self.kwargs.get(condition, {}).get("donor"))

    def test_t1_t2_t3_only_replace_requested_channels(self):
        out1 = self._apply("T1")
        self.assertTrue(np.array_equal(out1[:, :, 3], self.donor5[:, :, 3]))
        self.assertTrue(np.array_equal(out1[:, :, 4], self.rec5[:, :, 4]))
        out2 = self._apply("T2")
        self.assertTrue(np.array_equal(out2[:, :, 3], self.rec5[:, :, 3]))
        self.assertTrue(np.array_equal(out2[:, :, 4], self.donor5[:, :, 4]))
        out3 = self._apply("T3")
        self.assertTrue(np.array_equal(out3[:, :, 3], self.donor5[:, :, 3]))
        self.assertTrue(np.array_equal(out3[:, :, 4], self.donor5[:, :, 4]))
        self.assertTrue(np.array_equal(out3[:, :, :3], self.rec5[:, :, :3]))
        out4ch = apply_condition(self.rec4, "T1", donor=self.donor4)
        self.assertTrue(np.array_equal(out4ch[:, :, 3], self.donor4[:, :, 3]))
        self.assertTrue(np.array_equal(out4ch[:, :, :3], self.rec4[:, :, :3]))

    def test_t4_clears_fifth_and_t5_clears_only_fifth_inside_holes(self):
        out4 = self._apply("T4")
        self.assertTrue(np.all(out4[:, :, 4] == 0))
        self.assertTrue(np.array_equal(out4[:, :, 3], self.rec5[:, :, 3]))
        out5 = self._apply("T5")
        self.assertTrue(np.array_equal(out5[:, :, 3], self.rec5[:, :, 3]))
        self.assertTrue(np.all(out5[:, :, 4][self.hole] == 0))
        self.assertTrue(np.array_equal(out5[:, :, 4][~self.hole], self.rec5[:, :, 4][~self.hole]))

    def test_t6_replaces_only_receiver_holes_with_donor_generation(self):
        out = self._apply("T6")
        self.assertTrue(np.array_equal(out[:, :, 3], self.rec5[:, :, 3]))
        self.assertTrue(np.array_equal(out[:, :, 4][~self.hole], self.rec5[:, :, 4][~self.hole]))
        self.assertFalse(np.array_equal(out[:, :, 4][self.hole], self.rec5[:, :, 4][self.hole]))
        assert_condition_invariants(self.rec5, out, "T6")

    def test_t6_self_detects_wrong_generation_source(self):
        good = check_t6_self(self.rec5[:, :, 3], self.gen, self.rec5[:, :, 4])
        self.assertTrue(good["self_equal"])
        self.assertEqual(good["self_mismatch_px"], 0)
        # 只改洞内生成值，洞外保持逐位不变：拟合参数不变，重建洞内像素仍应不同。
        # SELF 验证结果可重建性，不能替代对源文件的 SHA-256 指纹核验。
        wrong_gen = self.gen.copy()
        wrong_gen[self.hole] = (
            (wrong_gen[self.hole].astype(np.int16) + 41) % 256
        ).astype(np.uint8)
        self.assertTrue(np.array_equal(wrong_gen[~self.hole], self.gen[~self.hole]))
        bad = check_t6_self(self.rec5[:, :, 3], wrong_gen, self.rec5[:, :, 4])
        self.assertFalse(bad["self_equal"])
        self.assertGreater(bad["self_mismatch_px"], 0)
        self.assertEqual(bad["fit_mode"], good["fit_mode"])
        self.assertEqual(bad["a"], good["a"])
        self.assertEqual(bad["b"], good["b"])

    def test_fused_outside_mismatch_blocks_t5_and_t6(self):
        bad = self.rec5.copy()
        bad[8, 10, 4] = np.uint8((int(bad[8, 10, 4]) + 1) % 256)
        self.assertFalse(check_fused_outside_equal(bad[:, :, 3], bad[:, :, 4])["outside_equal"])
        with self.assertRaises(FusionConsistencyError):
            apply_condition(bad, "T5")
        with self.assertRaises(FusionConsistencyError):
            apply_condition(bad, "T6", receiver_gen=self.gen, donor_gen=self.donor_gen)

    def test_five_channel_operations_reject_four_channel_input(self):
        for condition in ("T2", "T3", "T4", "T5", "T6"):
            with self.subTest(condition=condition), self.assertRaises(ConditionError):
                apply_condition(self.rec4, condition, donor=self.donor4)

    def test_invalid_condition_missing_inputs_and_bad_shapes_fail(self):
        with self.assertRaises(ConditionError):
            apply_condition(self.rec5, "T_UNKNOWN")
        with self.assertRaises(ConditionError):
            apply_condition(self.rec5, "T1")
        with self.assertRaises(ConditionError):
            apply_condition(self.rec5, "T1", donor=self.donor5[:5])
        with self.assertRaises(ConditionError):
            apply_condition(self.rec5, "T6", receiver_gen=self.gen)
        with self.assertRaises(ConditionError):
            apply_condition(
                self.rec5, "T6", receiver_gen=self.gen, donor_gen=self.donor_gen[:, :-1]
            )
        with self.assertRaises(ConditionError):
            apply_condition(self.rec5.astype(np.float32), "T0")
        with self.assertRaises(InvariantError):
            bad = self.rec5.copy()
            bad[0, 0, 0] ^= 1
            assert_condition_invariants(self.rec5, bad, "T0-R")

    def test_intervention_does_not_pollute_donor_or_original(self):
        original = self.rec5.copy()
        donor_before = self.donor5.copy()
        for condition in ("T0-R", "T1", "T2", "T3", "T4", "T5", "T6"):
            with self.subTest(condition=condition):
                out = self._apply(condition)
                out[0, 0, 0] ^= 255
                self.assertTrue(np.array_equal(self.rec5, original))
                self.assertTrue(np.array_equal(self.donor5, donor_before))

    def test_uint8_depth_difference_is_signed_and_does_not_wrap(self):
        a = np.array([0, 55, 255], dtype=np.uint8)
        b = np.array([255, 0, 1], dtype=np.uint8)
        diff = depth_abs_diff(a, b)
        self.assertEqual(diff.dtype, np.int32)
        self.assertEqual(diff.tolist(), [255, 55, 254])
        rec = np.zeros((1, 3, 4), dtype=np.uint8)
        out = rec.copy()
        out[:, :, 3] = np.array([[255, 0, 1]], dtype=np.uint8)
        stats = condition_change_stats(rec, out)
        self.assertEqual(stats["max_depth_diff"], 255)
        self.assertGreater(stats["real_mean_abs_depth_diff"], 80.0)


class TestHeterogeneousHoleMasks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rec5, cls.donor5, cls.rec_gen, cls.donor_gen = _hetero_base()
        cls.rec_hole = cls.rec5[:, :, 3] == 0
        cls.donor_hole = cls.donor5[:, :, 3] == 0
        cls.rec_only = cls.rec_hole & ~cls.donor_hole
        cls.donor_only = cls.donor_hole & ~cls.rec_hole
        cls.expected_mask_change = int(np.count_nonzero(cls.rec_hole != cls.donor_hole))

    def test_fixture_has_exclusive_holes_on_both_sides(self):
        self.assertGreater(int(np.count_nonzero(self.rec_only)), 0)
        self.assertGreater(int(np.count_nonzero(self.donor_only)), 0)
        self.assertEqual(
            self.expected_mask_change,
            int(np.count_nonzero(self.rec_only)) + int(np.count_nonzero(self.donor_only)),
        )

    def test_t1_hetero_mask_and_fourth_follow_donor(self):
        rec_before = self.rec5.copy()
        donor_before = self.donor5.copy()
        out = apply_condition(self.rec5, "T1", self.donor5)
        assert_condition_invariants(self.rec5, out, "T1", self.donor5)
        self.assertTrue(np.array_equal(out[:, :, 3], self.donor5[:, :, 3]))
        self.assertTrue(np.array_equal(out[:, :, 4], self.rec5[:, :, 4]))
        self.assertTrue(np.array_equal(out[:, :, 3] == 0, self.donor_hole))
        self.assertFalse(np.array_equal(out[:, :, 3] == 0, self.rec_hole))
        stats = condition_change_stats(self.rec5, out)
        self.assertEqual(stats["hole_mask_changed_px"], self.expected_mask_change)
        self.assertTrue(np.array_equal(out[:, :, :3], self.rec5[:, :, :3]))
        self.assertTrue(np.array_equal(self.rec5, rec_before))
        self.assertTrue(np.array_equal(self.donor5, donor_before))

    def test_t3_hetero_mask_and_both_paths_follow_same_donor(self):
        rec_before = self.rec5.copy()
        donor_before = self.donor5.copy()
        out = apply_condition(self.rec5, "T3", self.donor5)
        assert_condition_invariants(self.rec5, out, "T3", self.donor5)
        self.assertTrue(np.array_equal(out[:, :, 3], self.donor5[:, :, 3]))
        self.assertTrue(np.array_equal(out[:, :, 4], self.donor5[:, :, 4]))
        self.assertTrue(np.array_equal(out[:, :, 3] == 0, self.donor_hole))
        self.assertFalse(np.array_equal(out[:, :, 3] == 0, self.rec_hole))
        stats = condition_change_stats(self.rec5, out)
        self.assertEqual(stats["hole_mask_changed_px"], self.expected_mask_change)
        self.assertTrue(np.array_equal(out[:, :, :3], self.rec5[:, :, :3]))
        self.assertTrue(np.array_equal(self.rec5, rec_before))
        self.assertTrue(np.array_equal(self.donor5, donor_before))

    def test_tampered_t3_receiver_mask_raises_invariant_error(self):
        out = apply_condition(self.rec5, "T3", self.donor5)
        tampered = out.copy()
        tampered[:, :, 3][self.rec_only] = 0
        tampered[:, :, 3][self.donor_only] = 1
        self.assertTrue(np.array_equal(tampered[:, :, 3] == 0, self.rec_hole))
        self.assertFalse(np.array_equal(tampered[:, :, 3] == 0, self.donor_hole))
        with self.assertRaises(InvariantError):
            assert_condition_invariants(self.rec5, tampered, "T3", self.donor5)

    def test_t2_t4_t5_t6_preserve_receiver_hole_mask(self):
        cases = (
            ("T2", {"donor": self.donor5}),
            ("T4", {}),
            ("T5", {}),
            ("T6", {"receiver_gen": self.rec_gen, "donor_gen": self.donor_gen}),
        )
        for condition, kwargs in cases:
            with self.subTest(condition=condition):
                out = apply_condition(self.rec5, condition, **kwargs)
                assert_condition_invariants(
                    self.rec5, out, condition, kwargs.get("donor"),
                )
                self.assertTrue(np.array_equal(out[:, :, 3] == 0, self.rec_hole))
                stats = condition_change_stats(self.rec5, out)
                self.assertEqual(stats["hole_mask_changed_px"], 0)


class TestSummaryStatistics(unittest.TestCase):
    def test_hit_delta_uses_matching_t0(self):
        cases = [
            ((True, True, True), (True, True, True), 0),
            ((True, True, True), (True, True, False), -1),
            ((True, True, False), (True, True, True), 1),
        ]
        for t0_hits, cond_hits, expected in cases:
            with self.subTest(t0_hits=t0_hits, cond_hits=cond_hits):
                rows = []
                _append_pair(rows, t0_hits=t0_hits, cond_hits=cond_hits)
                summary = build_summary_rows(rows)
                t1 = next(r for r in summary if r["condition"] == "T1")
                self.assertEqual(t1["matched"], sum(cond_hits))
                self.assertEqual(
                    t1["common_with_t0"],
                    sum(a and b for a, b in zip(t0_hits, cond_hits)),
                )
                self.assertEqual(t1["hit_delta_vs_t0"], expected)

    def test_missed_pairs_do_not_fake_zero_error(self):
        rows = []
        _append_pair(
            rows,
            t0_hits=(False, False, True, True),
            cond_hits=(False, True, True, False),
        )
        paired = build_paired_rows(rows)
        both_missed = next(
            p for p in paired if p["condition"] == "T1" and p["receiver"] == "r0"
        )
        self.assertFalse(both_missed["t0_matched"])
        self.assertFalse(both_missed["condition_matched"])
        self.assertFalse(both_missed["both_matched"])
        self.assertIsNone(both_missed["original_nme"])
        self.assertIsNone(both_missed["condition_nme"])
        self.assertIsNone(both_missed["delta_nme"])
        self.assertIsNone(both_missed["delta_px_k0"])

        summary = build_summary_rows(rows, paired)
        t1 = next(r for r in summary if r["condition"] == "T1")
        self.assertEqual(t1["matched"], 2)
        self.assertEqual(t1["common_with_t0"], 1)
        self.assertAlmostEqual(t1["nme_delta_mean"], 0.01)
        self.assertAlmostEqual(t1["mean_nme_matched_only"], 0.11)
        self.assertAlmostEqual(t1["t0_mean_nme_common"], 0.10)
        self.assertAlmostEqual(t1["condition_mean_nme_common"], 0.11)

    def test_no_common_hit_gives_empty_paired_statistics(self):
        rows = []
        _append_pair(rows, t0_hits=(True, False), cond_hits=(False, True))
        paired = build_paired_rows(rows)
        summary = build_summary_rows(rows, paired)
        t1 = next(r for r in summary if r["condition"] == "T1")
        self.assertEqual(t1["common_with_t0"], 0)
        for field in (
            "t0_mean_nme_common",
            "condition_mean_nme_common",
            "nme_delta_mean",
            "nme_delta_median",
            "nme_delta_std",
        ):
            with self.subTest(field=field):
                self.assertIsNone(t1[field])
        for p in (p for p in paired if p["condition"] == "T1"):
            self.assertFalse(p["both_matched"])
            self.assertIsNone(p["delta_nme"])

    def test_seed_aggregate_mean_hit_delta_is_correct(self):
        conditional_hits = [
            (True, True, True),
            (True, True, False),
            (True, False, False),
        ]
        rows = []
        for seed, cond_hits in enumerate(conditional_hits):
            _append_pair(
                rows,
                seed=seed,
                t0_hits=(True, True, True),
                cond_hits=cond_hits,
                t0_nme=0.10,
                cond_nme=0.11 + 0.01 * seed,
            )
        aggregate = build_seed_aggregate(build_summary_rows(rows))
        row = next(r for r in aggregate if r["condition"] == "T1")
        self.assertEqual(row["n_seeds"], 3)
        self.assertEqual(row["mean_hit_delta"], -1.0)
        self.assertEqual(row["mean_common_with_t0"], 2.0)
        self.assertAlmostEqual(row["s0_nme_delta_mean"], 0.01)
        self.assertAlmostEqual(row["s1_nme_delta_mean"], 0.02)
        self.assertAlmostEqual(row["s2_nme_delta_mean"], 0.03)
        self.assertAlmostEqual(row["seed_mean_nme_delta"], 0.02)

    def test_seed_kind_and_offset_do_not_mix(self):
        rows = []
        specs = [
            dict(seed=0, kind="best", offset=5, t0_hits=(True, True, True),
                 cond_hits=(True, True, False), t0_nme=0.10, cond_nme=0.11),
            dict(seed=1, kind="best", offset=5, t0_hits=(True, True, True),
                 cond_hits=(True, True, True), t0_nme=0.20, cond_nme=0.24),
            dict(seed=0, kind="last", offset=5, t0_hits=(True, True, True),
                 cond_hits=(True, False, False), t0_nme=0.30, cond_nme=0.33),
            dict(seed=0, kind="best", offset=10, include_t0=False,
                 t0_hits=(True, True, True), cond_hits=(True, True, True),
                 t0_nme=0.10, cond_nme=0.14),
        ]
        for spec in specs:
            _append_pair(rows, **spec)
        summary = build_summary_rows(rows)
        t1_rows = [r for r in summary if r["condition"] == "T1"]
        self.assertEqual(len(t1_rows), 4)
        by_key = {(r["seed"], r["kind"], r["offset"]): r for r in t1_rows}
        expected = {
            (0, "best", 5): (3, 2, 2, 0, -1, 0.01),
            (1, "best", 5): (3, 3, 3, 0, 0, 0.04),
            (0, "last", 5): (3, 1, 1, 0, -2, 0.03),
            (0, "best", 10): (3, 3, 3, 0, 0, 0.04),
        }
        for key, (total, matched, common, _, hit_delta, nme_delta) in expected.items():
            with self.subTest(key=key):
                row = by_key[key]
                self.assertEqual(row["total_frames"], total)
                self.assertEqual(row["matched"], matched)
                self.assertEqual(row["common_with_t0"], common)
                self.assertEqual(row["hit_delta_vs_t0"], hit_delta)
                self.assertAlmostEqual(row["nme_delta_mean"], nme_delta)

        aggregate = build_seed_aggregate(summary)
        agg_by_key = {
            (r["kind"], r["offset"]): r for r in aggregate if r["condition"] == "T1"
        }
        best5 = agg_by_key[("best", 5)]
        self.assertEqual(best5["n_seeds"], 2)
        self.assertEqual(best5["mean_hit_delta"], -0.5)
        self.assertEqual(best5["mean_common_with_t0"], 2.5)
        self.assertAlmostEqual(best5["s0_nme_delta_mean"], 0.01)
        self.assertAlmostEqual(best5["s1_nme_delta_mean"], 0.04)
        self.assertAlmostEqual(best5["seed_mean_nme_delta"], 0.025)
        last5 = agg_by_key[("last", 5)]
        self.assertEqual(last5["n_seeds"], 1)
        self.assertEqual(last5["mean_hit_delta"], -2.0)
        self.assertAlmostEqual(last5["s0_nme_delta_mean"], 0.03)
        self.assertIsNone(last5["s1_nme_delta_mean"])
        best10 = agg_by_key[("best", 10)]
        self.assertEqual(best10["n_seeds"], 1)
        self.assertEqual(best10["mean_hit_delta"], 0.0)
        self.assertAlmostEqual(best10["s0_nme_delta_mean"], 0.04)
        self.assertIsNone(best10["s1_nme_delta_mean"])

    def test_missing_t0_is_not_silently_defaulted(self):
        rows = [
            _per_row("B", 0, "best", "T1", 5, "r0", True, 0.11),
        ]
        with self.assertRaises(KeyError):
            build_paired_rows(rows)
        with self.assertRaises(KeyError):
            build_summary_rows(rows)
        with self.assertRaises(KeyError):
            attach_prediction_shifts(rows)


if __name__ == "__main__":
    unittest.main()
