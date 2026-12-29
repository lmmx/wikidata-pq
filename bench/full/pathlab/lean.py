"""For limited disk, retire the main set's checkpoints before starting scholar finalise."""
import time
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
        retire = {}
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
            if folder.resolve() != folder.absolute():
                raise RuntimeError("unexpected checkpoint directory link")
            files = list(folder.glob("*/chunks-*.parquet"))
            for p in files:
                if p.resolve() != p.absolute() or not p.resolve().is_relative_to(folder.resolve()):
                    raise RuntimeError("checkpoint outside the private tree")
                if str(p.relative_to(folder)) not in expected:
                    raise RuntimeError(f"{p}: unknown checkpoint")
            retire[repo] = files
        for repo, files in retire.items():
            for p in files:
                p.unlink()
            if files:
                api._log("reclaimed", dict(repo=repo, files=len(files), t=time.time()))
        return result

    main.finalise = finalise
