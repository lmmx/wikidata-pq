"""For limited disk, retire the main set's checkpoints before starting scholar finalise."""
from functools import wraps

from pathlab.sink import Sink


def reclaim_after_finalise(main):
    from wikidata import compact, sort_by_id
    from wikidata.config import HF_USER, HUB_REVISION, REPO_TARGET, STATE_DIR, Table

    original = main.finalise

    @wraps(original)
    def finalise(*args, **kwargs):
        result = original(*args, **kwargs)
        # Only after the main run has joined, including refs and cleanup.
        # No early deletion if a verification (or any other step) failed.
        api = main.HfApi()
        if not isinstance(api, Sink) or api.store != "lean" or main.FINALISE_CROSS_RUN or main.SCHOLAR:
            raise RuntimeError("reclamation requires the serial offline main run")
        for table in Table:
            if table == Table.CLAIMS_LABELS:
                continue
            if sort_by_id.last_stage(STATE_DIR, table) != "done":
                raise RuntimeError(f"{table}: refuse to retire unverified inputs")
            repo = REPO_TARGET.format(hf_user=HF_USER, tbl=table)
            folder = api.checkpoints._dir(repo, HUB_REVISION)
            expected = compact.kept_files(table, STATE_DIR)
            if expected is None:
                raise RuntimeError("no verified inventory")
            # Enumerate the private tree, never take deletion paths from the ledger.
            files = list(folder.glob("*/chunks-*.parquet"))
            for p in files:
                if not p.resolve().is_relative_to(api.checkpoints.root.resolve()):
                    raise RuntimeError("checkpoint outside the private tree")
                if str(p.relative_to(folder)) not in expected:
                    raise RuntimeError(f"{p}: unknown checkpoint")
                p.unlink()
            if files:
                api._log("reclaimed", dict(repo=repo, files=len(files)))
        return result

    main.finalise = finalise
