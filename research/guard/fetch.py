"""Download the prompt-injection datasets (about 10 MB) at pinned revisions. Needs huggingface_hub."""
from huggingface_hub import HfApi, snapshot_download

from data import DATA, SOURCES, _folder

if __name__ == "__main__":
    DATA.mkdir(parents=True, exist_ok=True)
    for repo, (revision, licence) in SOURCES.items():
        full = next(c.commit_id for c in HfApi().list_repo_commits(repo, repo_type="dataset") if c.commit_id.startswith(revision))
        snapshot_download(repo, repo_type="dataset", revision=full, local_dir=_folder(repo))
        print(f"{repo}  (licence: {licence})")
