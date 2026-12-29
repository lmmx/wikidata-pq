"""Inject checkpoint damage on each side of two real ledger transitions."""
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from case import environment


class Restart(unittest.TestCase):
    def test_reclaim(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(
            os.environ, environment("lean", 0) | {"WIKIDATA_RELEASE": "20261221", "WIKIDATA_SCHOLAR": ""}
        ):
            import test_sink
            from pathlab.lean import reclaim_after_finalise
            from wikidata import compact, config, sort_by_id

            hub = test_sink.Sink(Path(tmp) / "fakehub")
            repo = config.REPO_TARGET.format(hf_user=config.HF_USER, tbl=config.Table.LABEL)
            name = "en/chunks-00000-00000.parquet"
            path = hub.checkpoints._dir(repo, config.HUB_REVISION) / name
            path.parent.mkdir(parents=True)
            path.write_bytes(b"sample")
            main = SimpleNamespace(SCHOLAR=False, FINALISE_CROSS_RUN=False, HfApi=lambda: hub)
            with (patch.object(compact, "kept_files", return_value={name: [6, "sample"]}),
                  patch.object(sort_by_id, "last_stage", return_value="written") as stage):
                main.finalise = lambda: None
                reclaim_after_finalise(main)
                with self.assertRaisesRegex(RuntimeError, "unverified"):
                    main.finalise()
                self.assertTrue(path.exists())
                stage.side_effect = lambda state, t: "written" if t == config.Table.ENTITIES else "done"
                with self.assertRaisesRegex(RuntimeError, "unverified"):
                    main.finalise()
                self.assertTrue(path.exists())
                stage.side_effect = None
                stage.return_value = "done"
                path.parent.with_name("linked").symlink_to(path.parent, target_is_directory=True)
                with self.assertRaisesRegex(RuntimeError, "outside"):
                    main.finalise()
                self.assertTrue(path.exists())
                path.parent.with_name("linked").unlink()
                main.finalise()
                self.assertFalse(path.exists())
                main.finalise()
                self.assertEqual(len((hub.logs / "reclaimed.jsonl").read_text().splitlines()), 1)

    def test_sourced(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(
            os.environ, environment("retire", 0) | {"WIKIDATA_RELEASE": "20261221", "WIKIDATA_SCHOLAR": ""}
        ):
            import test_sink
            from pathlab.lean import reclaim_at_sort
            from wikidata import compact, config, sort_by_id

            hub = test_sink.Sink(Path(tmp) / "fakehub")
            main = SimpleNamespace(SCHOLAR=False, HfApi=lambda: hub)
            label = config.Table.LABEL
            repo = config.REPO_TARGET.format(hf_user=config.HF_USER, tbl=label)
            folder = hub.checkpoints._dir(repo, config.HUB_REVISION)
            expected = {}
            for key in ("en", "fr"):
                name = f"{key}/chunks-00000-00000.parquet"
                path = folder / name
                path.parent.mkdir(parents=True)
                path.write_bytes(b"sample")
                expected[name] = [6, "test"]
            with (patch.object(compact, "kept_files", return_value=expected),
                  patch.object(compact, "last_stage", return_value="done") as state,
                  patch.object(sort_by_id, "last_stage", return_value=None) as stage,
                  patch.object(sort_by_id, "remove_compact_src") as normal):
                reclaim_at_sort(main)
                with self.assertRaisesRegex(RuntimeError, "no verified"):
                    sort_by_id.remove_compact_src(label)
                stage.return_value = "sourced"
                state.return_value = "written"
                with self.assertRaisesRegex(RuntimeError, "no verified"):
                    sort_by_id.remove_compact_src(label)
                normal.assert_not_called()
                self.assertEqual(len(list(folder.rglob("*.parquet"))), 2)
                state.return_value = "done"
                path.unlink()  # stopped partway through removal
                sort_by_id.remove_compact_src(label)
                sort_by_id.remove_compact_src(label)
                self.assertEqual(normal.call_count, 2)
                self.assertFalse(list(folder.rglob("*.parquet")))
                self.assertEqual(len((hub.logs / "reclaimed.jsonl").read_text().splitlines()), 1)

    def test_restart(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(
            os.environ, environment("both", 0) | {"WIKIDATA_RELEASE": "20261221", "WIKIDATA_SCHOLAR": ""}
        ):
            import test_sink  # installs the offline stand-in module
            from pathlab.sink import configure
            from wikidata import compact, config
            from wikidata.push import core, groups

            hub = test_sink.Sink(Path(tmp) / "fakehub")
            group = groups.Group(0, 0, 0)
            table = config.Table.LABEL
            repos = {t: "local/wikidata-" + str(t) for t in config.Table}
            stage, state = Path(tmp) / "stage", Path(tmp) / "state"
            name = f"en/{group.name}.parquet"
            src = stage / table / name
            src.parent.mkdir(parents=True)
            src.write_bytes(b"good")
            core._record_staged(table, group, stage, {"en": src})
            original = core.verify_group
            with (patch.object(config, "STATE_DIR", state),
                  patch.object(compact, "COMPACT_DIR", Path(tmp) / "compact"),
                  patch.object(compact, "last_chunk", return_value=0),
                  patch.object(compact, "rewrite_table", side_effect=AssertionError("rewrite reached")),
                  patch.object(core, "verify_group", original)):
                configure(SimpleNamespace(SCHOLAR=False))
                src.unlink()
                with self.assertRaisesRegex(RuntimeError, "merged inventory"):
                    core.verify_group(group, repos, stage, hub)
                src.write_bytes(b"good")
                hub.upload_folder(repos[table], stage / table, "*/*.parquet", config.HUB_REVISION)
                groups.record_stage(state, group, "pushed")
                checked = core.verify_group(group, repos, stage, hub)
                core.record_verified(state, group, checked)
                groups.record_stage(state, group, "done")
                src.unlink()
                out = compact._src_dir(table)
                hub.snapshot_download(repos[table], local_dir=out, revision=config.HUB_REVISION,
                                      allow_patterns="*/chunks-*.parquet")
                compact.record_stage(state, table, "downloaded")
                for fault in ("extra", "changed", "missing"):
                    path = out / name
                    if fault == "extra":
                        path.with_name("extra.parquet").write_bytes(b"oops")
                    elif fault == "changed":
                        path.with_name("extra.parquet").unlink()
                        path.write_bytes(b"evil")
                    else:
                        path.unlink()
                    with self.assertRaisesRegex(RuntimeError, "checkpoint"):
                        compact.compact_table(table, repos[table], state)
                    self.assertEqual(compact.last_stage(state, table), "downloaded")
                path.write_bytes(b"good")
                with self.assertRaisesRegex(AssertionError, "rewrite reached"):
                    compact.compact_table(table, repos[table], state)


if __name__ == "__main__":
    unittest.main()
