"""For limited disk, release verified private checkpoints in two separate arms."""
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
            files = eligible(api.checkpoints._dir(repo, HUB_REVISION), compact.kept_files(table, STATE_DIR))
            retire[repo] = files
        for repo, files in retire.items():
            for p in files:
                p.unlink()
            if files:
                api._log("reclaimed", dict(repo=repo, files=len(files), t=time.time()))
        return result

    main.finalise = finalise


def eligible(folder, expected):
    if expected is None:
        raise RuntimeError("no verified inventory")
    # Enumerate the private tree, never take deletion paths from the ledger.
    # A previously removed subset is valid on a restart.
    if folder.resolve() != folder.absolute():
        raise RuntimeError("unexpected checkpoint directory link")
    files = list(folder.glob("*/chunks-*.parquet"))
    for p in files:
        if p.resolve() != p.absolute() or not p.resolve().is_relative_to(folder.resolve()):
            raise RuntimeError("checkpoint outside the private tree")
        if str(p.relative_to(folder)) not in expected:
            raise RuntimeError(f"{p}: unknown checkpoint")
    return files


def reclaim_at_sort(main):
    """Immediately after check_compacted_copy and the durable sourced row.

    remove_compact_src runs again on restart, before new sort work. A
    later sort stage may reach it with an already empty private folder.
    """
    from wikidata import compact, sort_by_id
    from wikidata.config import HF_USER, HUB_REVISION, REPO_TARGET, STATE_DIR, Table

    original = sort_by_id.remove_compact_src

    @wraps(original)
    def remove(table):
        if table != Table.CLAIMS_LABELS:
            api = main.HfApi()
            if not isinstance(api, Sink) or not api.retire or api.store != "disk":
                raise RuntimeError("not a private retirement run")
            repo = REPO_TARGET.format(hf_user=HF_USER, tbl=table)
            files = eligible(api.checkpoints._dir(repo, HUB_REVISION), compact.kept_files(table, STATE_DIR))
            if files:
                if compact.last_stage(STATE_DIR, table) != "done" or sort_by_id.last_stage(STATE_DIR, table) != "sourced":
                    raise RuntimeError(f"{table}: no verified sort input")
                size = sum(p.stat().st_size for p in files)
                for path in files:
                    path.unlink()
                api._log("reclaimed", dict(repo=repo, files=len(files), bytes=size, t=time.time(),
                                           stage="sourced", table=table, scholar=main.SCHOLAR))
        return original(table)

    sort_by_id.remove_compact_src = remove
