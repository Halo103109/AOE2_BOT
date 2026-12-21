"""Offline unit tests for tools.bridge_assets using synthetic models and mock manifests."""
from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import stat
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tools import bridge_assets as ba, xs_study


def _model(topic: str, features: list[str], actions: list[str]) -> dict:
    f, a = len(features), len(actions)
    return dict(
        schema="apprentice.mlp.v1",
        topic=topic,
        features=list(features),
        actions=list(actions),
        mean=[0.0] * f,
        scale=[1.0] * f,
        w1=[[0.25 * (j + 1) for j in range(f)]],
        b1=[0.0],
        w2=[[float(k)] for k in range(a)],
        b2=[0.0] * a,
    )


def _synthetic_models() -> dict[str, dict]:
    return {
        "E03": _model("E03", ["wood", "workers"], ["delayed", "immediate", "none"]),
        "E04": _model("E04", ["gold", "stone", "workers"], ["delayed", "immediate", "none"]),
        "cavalry": _model(
            "cavalry",
            ["hp", "foe_dist_ct", "missing_foe_dist_ct", "can_withdraw"],
            ["attack", "guard", "withdraw"],
        ),
        # Mirrors real siege-17 where missing_eco_path_in_fire appears without raw eco_path_in_fire.
        "siege": _model(
            "siege",
            ["hp", "missing_eco_path_in_fire", "can_withdraw"],
            ["attack_building", "guard", "withdraw"],
        ),
        "naval": _model(
            "naval",
            ["hp", "fixed_fire_margin_ct", "missing_fixed_fire_margin_ct", "eco_path_in_fire", "can_flank"],
            ["attack_threat", "flank", "withdraw"],
        ),
    }


def _write_fixture(root: Path, models: dict[str, dict] | None = None):
    assets = root / "assets"
    assets.mkdir(exist_ok=True)
    models = _synthetic_models() if models is None else models
    networks = {}
    expected_sources = {}
    expected_layouts = {}
    for topic in ba.TOPICS:
        report, xs_bytes, map_bytes = xs_study._artifact(models[topic])
        (assets / f"{topic}.xs").write_bytes(xs_bytes)
        (assets / f"{topic}.goals.json").write_bytes(map_bytes)
        networks[topic] = report
        expected_sources[topic] = xs_bytes
        expected_layouts[topic] = json.loads(map_bytes.decode("ascii"))
    manifest_data = dict(schema=ba.SCHEMA, networks=networks)
    manifest_path = root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest_data, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return assets, manifest_path, manifest_data, expected_sources, expected_layouts


def _update_mapping(assets: Path, manifest_path: Path, manifest_data: dict, topic: str, raw: bytes) -> None:
    (assets / f"{topic}.goals.json").write_bytes(raw)
    manifest_data["networks"][topic]["mapping_sha256"] = sha256(raw).hexdigest()
    manifest_path.write_text(json.dumps(manifest_data, sort_keys=True, indent=2) + "\n", encoding="utf-8")


class BridgeAssetsTest(unittest.TestCase):
    def test_tracked_manifest_is_derived_from_repo_and_valid(self):
        self.assertEqual(ba.MANIFEST, xs_study.CHECKS)
        entries = ba._manifest()
        self.assertEqual(tuple(entries), ba.TOPICS)
        for topic, entry in entries.items():
            self.assertEqual(len(entry["xs_sha256"]), 64)
            self.assertEqual(len(entry["mapping_sha256"]), 64)
            self.assertEqual(sum(entry["features"].values()), entry["inputs"])
            self.assertGreater(entry["xs_bytes"], 0)
            self.assertLessEqual(entry["xs_bytes"], ba.MAX_XS)
        # Ensure no hardcoded SHA-256 digests appear in bridge_assets.py.
        source_text = Path(ba.__file__).read_text(encoding="utf-8")
        self.assertIsNone(re.search(r"[0-9a-f]{64}", source_text))

    def test_load_valid_bundle_and_ignore_extra_files_and_subdirs(self):
        with TemporaryDirectory() as tmp:
            assets, manifest_path, _, want_src, want_lay = _write_fixture(Path(tmp))
            # Extra files, malformed JSON, broken symlink, and nested subdir must be ignored.
            (assets / "unrelated.json").write_text("{corrupt", encoding="utf-8")
            (assets / "extra.xs").write_bytes(b"\x00\xffbad")
            nested = assets / "nested_subdir"
            nested.mkdir()
            (nested / "E03.xs").write_bytes(b"wrong")
            (nested / "E03.goals.json").write_text("{broken", encoding="utf-8")
            try:
                (assets / "dangling.xs").symlink_to(Path(tmp) / "does-not-exist")
            except OSError:
                pass

            def forbid(*_args, **_kwargs):
                raise AssertionError("directory scan must not be called")

            with patch.object(ba, "MANIFEST", manifest_path), \
                    patch.object(os, "listdir", side_effect=forbid), \
                    patch.object(os, "scandir", side_effect=forbid), \
                    patch.object(Path, "iterdir", side_effect=forbid), \
                    patch.object(Path, "glob", side_effect=forbid), \
                    patch.object(Path, "rglob", side_effect=forbid):
                sources, layouts = ba.load(assets)
                sources_str, layouts_str = ba.load(str(assets))

            self.assertEqual(tuple(sources), ba.TOPICS)
            self.assertEqual(tuple(layouts), ba.TOPICS)
            self.assertEqual(sources, want_src)
            self.assertEqual(layouts, want_lay)
            self.assertEqual(sources_str, want_src)
            self.assertEqual(layouts_str, want_lay)
            # Siege fixture exercises raw_inputs > counts["raw"].
            self.assertGreater(len(layouts["siege"]["raw_inputs"]), layouts["siege"]["counts"]["raw"])

    def test_does_not_parse_xs_syntax(self):
        with TemporaryDirectory() as tmp:
            assets, manifest_path, manifest_data, _, _ = _write_fixture(Path(tmp))
            raw_xs = b"not valid XS syntax @@@\n"
            (assets / "E03.xs").write_bytes(raw_xs)
            manifest_data["networks"]["E03"]["xs_bytes"] = len(raw_xs)
            manifest_data["networks"]["E03"]["xs_sha256"] = sha256(raw_xs).hexdigest()
            manifest_path.write_text(json.dumps(manifest_data, sort_keys=True) + "\n", encoding="utf-8")
            with patch.object(ba, "MANIFEST", manifest_path):
                sources, _ = ba.load(assets)
            self.assertEqual(sources["E03"], raw_xs)

    def test_rejects_sha256_and_length_mismatches(self):
        with TemporaryDirectory() as tmp:
            assets, manifest_path, manifest_data, want_src, _ = _write_fixture(Path(tmp))
            # Flip 1 byte in E03.xs preserving length -> sha256 mismatch.
            flipped = bytes([want_src["E03"][0] ^ 1]) + want_src["E03"][1:]
            (assets / "E03.xs").write_bytes(flipped)
            with patch.object(ba, "MANIFEST", manifest_path):
                with self.assertRaisesRegex(ValueError, "sha256 mismatch"):
                    ba.load(assets)

            # Wrong byte length on E03.xs -> size error.
            (assets / "E03.xs").write_bytes(want_src["E03"] + b" ")
            with patch.object(ba, "MANIFEST", manifest_path):
                with self.assertRaisesRegex(ValueError, "unexpected size"):
                    ba.load(assets)

            # Restore E03.xs, tamper naval.goals.json -> sha256 mismatch.
            (assets / "E03.xs").write_bytes(want_src["E03"])
            naval_map = (assets / "naval.goals.json").read_bytes()
            (assets / "naval.goals.json").write_bytes(naval_map + b" ")
            with patch.object(ba, "MANIFEST", manifest_path):
                with self.assertRaisesRegex(ValueError, "sha256 mismatch"):
                    ba.load(assets)

            # Oversized goals.json rejected before reading full content.
            (assets / "naval.goals.json").write_bytes(b" " * (ba.MAX_JSON + 1))
            with patch.object(ba, "MANIFEST", manifest_path):
                with self.assertRaisesRegex(ValueError, "unexpected size"):
                    ba.load(assets)

    def test_rejects_goal_layout_and_protocol_violations_even_with_matching_hash(self):
        cases = []

        def add(name, topic, mutator):
            cases.append((name, topic, mutator))

        add("swapped_topic", "E03", lambda d, m: d.__setitem__("topic", "E04"))
        add("wrong_schema", "E03", lambda d, m: d.__setitem__("schema", "other.v1"))
        add("wrong_reset", "E03", lambda d, m: d.__setitem__("reset", "otherReset"))
        add("wrong_submit", "E03", lambda d, m: d.__setitem__("submit", "otherObserve"))
        add("wrong_empty_raw", "E03", lambda d, m: d.__setitem__("empty_raw", -1))
        add("wrong_abstain", "E03", lambda d, m: d.__setitem__("result_abstain", 0))
        add("wrong_index_base", "E03", lambda d, m: d.__setitem__("result_index_base", 1))
        add("bool_index_base", "E03", lambda d, m: d.__setitem__("result_index_base", False))
        add("float_goal", "E03", lambda d, m: d["features"][0].__setitem__("goal", 12300.0))
        add("feature_gap", "E03", lambda d, m: d["features"][1].__setitem__("goal", 12302))
        add("action_gap", "E03", lambda d, m: d["actions"][1].__setitem__("goal", 12602))
        add("raw_gap", "E03", lambda d, m: d["raw_inputs"][1].__setitem__("goal", 12802))
        add("goal_overlap_feature_action", "E03", lambda d, m: d["features"][1].__setitem__("goal", 12600))
        add("goal_overlap_raw_stage", "E03", lambda d, m: d["raw_inputs"][0].__setitem__("goal", 12701))
        add("goal_out_of_bounds", "E03", lambda d, m: d["raw_inputs"][0].__setitem__("goal", 13056))
        add("wrong_stage_goal", "E03", lambda d, m: d.__setitem__("stage_goal", 12702))
        add("wrong_result_goal", "E03", lambda d, m: d.__setitem__("result_goal", 12705))
        add("unsorted_raw_inputs", "E03", lambda d, m: d["raw_inputs"].reverse())
        add("wrong_raw_kind", "cavalry", lambda d, m: d["raw_inputs"][0].__setitem__("kind", "int"))
        add("wrong_feature_kind", "cavalry", lambda d, m: d["features"][2].__setitem__("kind", "raw"))
        add("wrong_feature_source", "cavalry", lambda d, m: d["features"][3].__setitem__("source", "guard"))
        add("missing_feature_goal", "E03", lambda d, m: d["features"][0].pop("goal"))
        add("missing_action_goal", "E03", lambda d, m: d["actions"][0].pop("goal"))
        add("raw_inputs_not_list", "E03", lambda d, m: d.__setitem__("raw_inputs", {}))
        add("extra_top_key", "E04", lambda d, m: d.__setitem__("extra", 1))
        add("manifest_inputs_mismatch", "E03", lambda d, m: (
            m["networks"]["E03"].__setitem__("inputs", 3),
            m["networks"]["E03"]["features"].__setitem__("raw", 3),
        ))
        add("manifest_actions_mismatch", "E03", lambda d, m: m["networks"]["E03"].__setitem__("actions", 2))
        add("manifest_raw_inputs_mismatch", "E03", lambda d, m: m["networks"]["E03"].__setitem__("raw_inputs", 1))
        add("manifest_counts_mismatch", "cavalry", lambda d, m: m["networks"]["cavalry"].__setitem__(
            "features", {"raw": 3, "missing": 1, "legal": 0}))

        for name, topic, mutator in cases:
            with self.subTest(case=name), TemporaryDirectory() as tmp:
                assets, manifest_path, manifest_data, _, want_lay = _write_fixture(Path(tmp))
                layout = deepcopy(want_lay[topic])
                mutator(layout, manifest_data)
                raw = (json.dumps(layout, sort_keys=True, ensure_ascii=True, indent=2) + "\n").encode("ascii")
                _update_mapping(assets, manifest_path, manifest_data, topic, raw)
                with patch.object(ba, "MANIFEST", manifest_path):
                    with self.assertRaises(ValueError):
                        ba.load(assets)

    def test_rejects_corrupt_non_ascii_duplicate_and_non_finite_json(self):
        bad_payloads = [
            ("corrupt", b"{not json"),
            ("non_object", b"[]"),
            ("non_ascii", '{"topic":"\u4e2d\u6587"}'.encode("utf-8")),
            ("duplicate_key", b'{"topic":"E03","topic":"E03"}'),
            ("nan", b'{"result_index_base":NaN}'),
            ("inf", b'{"result_index_base":Infinity}'),
            ("overflow", b'{"result_index_base":1e500}'),
        ]
        for label, payload in bad_payloads:
            with self.subTest(payload=label), TemporaryDirectory() as tmp:
                assets, manifest_path, manifest_data, _, _ = _write_fixture(Path(tmp))
                _update_mapping(assets, manifest_path, manifest_data, "E03", payload)
                with patch.object(ba, "MANIFEST", manifest_path):
                    with self.assertRaises(ValueError):
                        ba.load(assets)

        # Also reject duplicate keys and non-finite numbers in manifest itself.
        for label, transform in [
            ("dup_manifest", lambda s: s.replace('"schema":', '"schema":"x","schema":', 1)),
            ("nan_manifest", lambda s: s.replace('"xs_bytes":', '"extra":NaN,"xs_bytes":', 1)),
            ("bad_schema", lambda s: s.replace(ba.SCHEMA, "other.v1", 1)),
            ("non_object_manifest", lambda _s: "[]"),
        ]:
            with self.subTest(manifest=label), TemporaryDirectory() as tmp:
                assets, manifest_path, _, _, _ = _write_fixture(Path(tmp))
                manifest_path.write_text(transform(manifest_path.read_text(encoding="utf-8")), encoding="utf-8")
                with patch.object(ba, "MANIFEST", manifest_path):
                    with self.assertRaises(ValueError):
                        ba.load(assets)

    def test_rejects_invalid_manifest_entries(self):
        mutations = [
            ("missing_topic", lambda d: d["networks"].pop("naval")),
            ("extra_topic", lambda d: d["networks"].__setitem__("extra", deepcopy(d["networks"]["E03"]))),
            ("uppercase_sha", lambda d: d["networks"]["E03"].__setitem__("xs_sha256", "A" * 64)),
            ("short_sha", lambda d: d["networks"]["E03"].__setitem__("mapping_sha256", "a" * 63)),
            ("bool_xs_bytes", lambda d: d["networks"]["E03"].__setitem__("xs_bytes", True)),
            ("zero_xs_bytes", lambda d: d["networks"]["E03"].__setitem__("xs_bytes", 0)),
            ("oversize_xs_bytes", lambda d: d["networks"]["E03"].__setitem__("xs_bytes", ba.MAX_XS + 1)),
            ("bad_counts_sum", lambda d: d["networks"]["E03"]["features"].__setitem__("legal", 5)),
            ("inputs_over_max", lambda d: d["networks"]["E03"].__setitem__("inputs", 257)),
            ("actions_over_max", lambda d: d["networks"]["E03"].__setitem__("actions", 65)),
        ]
        for label, mutate in mutations:
            with self.subTest(case=label), TemporaryDirectory() as tmp:
                assets, manifest_path, manifest_data, _, _ = _write_fixture(Path(tmp))
                mutate(manifest_data)
                manifest_path.write_text(json.dumps(manifest_data) + "\n", encoding="utf-8")
                with patch.object(ba, "MANIFEST", manifest_path):
                    with self.assertRaises(ValueError):
                        ba.load(assets)

    def test_rejects_bad_folder_missing_files_symlinks_reparse_and_escape(self):
        for bad in (None, 123, b"/tmp"):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                ba.load(bad)  # type: ignore[arg-type]
        for bad in ("", "   ", "bad\x00path"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                ba.load(bad)  # type: ignore[arg-type]

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            assets, manifest_path, _, _, _ = _write_fixture(root)
            with patch.object(ba, "MANIFEST", manifest_path):
                # Missing directory.
                with self.assertRaises(FileNotFoundError):
                    ba.load(root / "missing")
                # Regular file passed as folder.
                with self.assertRaises(ValueError):
                    ba.load(manifest_path)

                # Symlinked folder, .xs, .goals.json, and manifest.
                try:
                    link_dir = root / "assets-link"
                    link_dir.symlink_to(assets, target_is_directory=True)
                except OSError:
                    link_dir = None
                if link_dir is not None:
                    with self.assertRaisesRegex(ValueError, "ordinary local path"):
                        ba.load(link_dir)

                    link_manifest = root / "manifest-link.json"
                    link_manifest.symlink_to(manifest_path)
                    with patch.object(ba, "MANIFEST", link_manifest):
                        with self.assertRaisesRegex(ValueError, "ordinary local path"):
                            ba.load(assets)

                    for fname in ("E03.xs", "E03.goals.json"):
                        target = assets / fname
                        saved = target.read_bytes()
                        outside = root / f"outside-{fname}"
                        outside.write_bytes(saved)
                        target.unlink()
                        target.symlink_to(outside)
                        with self.assertRaisesRegex(ValueError, "ordinary local path"):
                            ba.load(assets)
                        target.unlink()
                        target.write_bytes(saved)

                # Missing file.
                saved_naval = (assets / "naval.xs").read_bytes()
                (assets / "naval.xs").unlink()
                with self.assertRaises(FileNotFoundError):
                    ba.load(assets)
                (assets / "naval.xs").write_bytes(saved_naval)

                # Directory in place of a topic file.
                saved_e04 = (assets / "E04.xs").read_bytes()
                (assets / "E04.xs").unlink()
                (assets / "E04.xs").mkdir()
                with self.assertRaisesRegex(ValueError, "ordinary local path"):
                    ba.load(assets)
                (assets / "E04.xs").rmdir()
                (assets / "E04.xs").write_bytes(saved_e04)

                # Simulated Windows reparse point on folder and file.
                real_lstat = Path.lstat

                class ReparseStat:
                    def __init__(self, inner):
                        self._inner = inner
                        self.st_file_attributes = stat.FILE_ATTRIBUTE_REPARSE_POINT

                    def __getattr__(self, item):
                        return getattr(self._inner, item)

                for target_path in (assets, assets / "E03.xs", assets / "E03.goals.json", manifest_path):
                    def fake_lstat(path_self, target=target_path):
                        info = real_lstat(path_self)
                        return ReparseStat(info) if path_self == target else info

                    with self.subTest(reparse=target_path.name), patch.object(Path, "lstat", fake_lstat):
                        with self.assertRaisesRegex(ValueError, "ordinary local path"):
                            ba.load(assets)

                # Simulated resolved path escape outside root.
                real_resolve = Path.resolve

                def fake_resolve(path_self, strict=False):
                    if path_self == assets / "E03.xs":
                        return root / "escaped.xs"
                    return real_resolve(path_self, strict=strict)

                with patch.object(Path, "resolve", fake_resolve):
                    with self.assertRaisesRegex(ValueError, "escapes root directory"):
                        ba.load(assets)

                # Simulated TOCTOU inode change between lstat and open/fstat.
                real_fstat = os.fstat

                def fake_fstat(fd):
                    res = real_fstat(fd)
                    return type("FakeStat", (), {
                        "st_mode": res.st_mode,
                        "st_dev": res.st_dev,
                        "st_ino": res.st_ino + 1,
                    })()

                with patch.object(os, "fstat", fake_fstat):
                    with self.assertRaisesRegex(ValueError, "changed while opening"):
                        ba.load(assets)


if __name__ == "__main__":
    unittest.main()
