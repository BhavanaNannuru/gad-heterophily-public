"""Hugging Face Hub sync for splits and results.

The HF dataset repo mirrors the local folders:
  splits/{dataset}/rate{rr}_seed{s}.pt
  results/runs/{phase}/{dataset}/{model}/rate{rr}_seed{s}_{hash}/{metrics.json, scores.npz, model.pt}
  raw_data/{Amazon.mat, YelpChi.mat}
  results/analysis/*, results/figures/*
"""
import os
import time
from pathlib import Path

# upload/download progress bars flood notebook output; our own log lines are enough
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

from gad.config import HF_REPO, ROOT


class HubSync:
    def __init__(self, repo_id: str | None = HF_REPO, root: Path = ROOT,
                 every_n: int = 10, every_seconds: int = 900):
        self.repo_id, self.root = repo_id, Path(root)
        self.every_n, self.every_seconds = every_n, every_seconds
        self.pending: list[Path] = []
        self.last = time.time()
        self.api = None
        if repo_id:
            from huggingface_hub import HfApi
            from huggingface_hub.utils import disable_progress_bars

            disable_progress_bars()

            self.api = HfApi()
            self.api.create_repo(repo_id, repo_type="dataset", private=True, exist_ok=True)

    @property
    def enabled(self):
        return self.api is not None

    def download(self, patterns: list[str]):
        """Pull matching files from the Hub into the local root (used for resuming)."""
        if not self.enabled:
            return
        from huggingface_hub import snapshot_download

        snapshot_download(self.repo_id, repo_type="dataset", local_dir=str(self.root),
                          allow_patterns=patterns)

    def add_run(self, *paths: Path):
        """Queue the files of one finished run; flush every `every_n` runs or `every_seconds`."""
        self.pending.extend(Path(p) for p in paths)
        self.pending_runs = getattr(self, "pending_runs", 0) + 1
        if self.pending_runs >= self.every_n or time.time() - self.last > self.every_seconds:
            self.flush()

    def flush(self, message: str = "sync results"):
        if not self.enabled or not self.pending:
            self.pending, self.pending_runs = [], 0
            return
        from huggingface_hub import CommitOperationAdd

        ops = [CommitOperationAdd(path_in_repo=str(p.relative_to(self.root)), path_or_fileobj=str(p))
               for p in self.pending if p.exists()]
        for attempt in range(3):
            try:
                self.api.create_commit(self.repo_id, repo_type="dataset", operations=ops,
                                       commit_message=f"{message} ({len(ops)} files)")
                break
            except Exception as e:  # network hiccup / rate limit: back off and retry
                print(f"[hub] upload failed ({e}); retry {attempt + 1}/3")
                time.sleep(30 * (attempt + 1))
        else:
            print("[hub] giving up for now; files stay pending")
            return
        print(f"[hub] uploaded {len(ops)} files")
        self.pending = []
        self.pending_runs = 0
        self.last = time.time()

    def upload_folder(self, folder: Path, message: str):
        if not self.enabled:
            return
        folder = Path(folder)
        self.api.upload_folder(repo_id=self.repo_id, repo_type="dataset", folder_path=str(folder),
                               path_in_repo=str(folder.relative_to(self.root)), commit_message=message)
