"""Private Hugging Face checkpoint synchronization for Model 1 in-progress runs.

Safety policy:
  In-progress Model 1 checkpoints MUST remain **private** under `OSAILABS` until
  explicitly promoted to a public base repository. `upload_checkpoint_tag` enforces
  `private=True` and verifies the remote repository visibility before uploading.
"""

from __future__ import annotations

from pathlib import Path

DEFAULT_PRIVATE_CKPT_REPO = "OSAILABS/model1-seed-ckpt"


def download_seed_bundle(
    repo_id: str = DEFAULT_PRIVATE_CKPT_REPO,
    *,
    tag: str = "seed-v0-rl",
    local_dir: str | Path = "/content/checkpoints/model1-seed-ckpt",
    revision: str | None = None,
) -> tuple[Path, Path]:
    """Download `tokenizer/` and `checkpoints/<tag>/` from a private HF checkpoint repo.

    Returns `(ckpt_dir, tokenizer_dir)`.
    """
    from huggingface_hub import snapshot_download  # type: ignore[import-not-found]

    dst = Path(local_dir)
    dst.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=repo_id,
        repo_type="model",
        revision=revision,
        local_dir=str(dst),
        allow_patterns=["tokenizer/*", f"checkpoints/{tag}/**", f"checkpoints/{tag}/*"],
    )
    return dst / "checkpoints" / tag, dst / "tokenizer"


def upload_checkpoint_tag(
    local_ckpt_dir: str | Path,
    *,
    tag: str,
    repo_id: str = DEFAULT_PRIVATE_CKPT_REPO,
    commit_message: str | None = None,
    allow_public: bool = False,
) -> str:
    """Upload one checkpoint folder to `checkpoints/<tag>/` inside a private HF repo.

    Refuses to upload if the target repo is public unless `allow_public=True`.
    """
    from huggingface_hub import HfApi  # type: ignore[import-not-found]

    src = Path(local_ckpt_dir)
    if not src.is_dir():
        raise FileNotFoundError(f"Checkpoint directory not found: {src}")

    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="model", private=not allow_public, exist_ok=True)
    info = api.repo_info(repo_id=repo_id, repo_type="model")
    if not allow_public and not info.private:
        raise PermissionError(
            f"Refusing to upload in-progress checkpoint to public repo {repo_id!r}. "
            "Keep development checkpoints private or explicitly pass allow_public=True."
        )

    msg = commit_message or f"Upload private Model 1 checkpoint checkpoints/{tag}"
    commit = api.upload_folder(
        folder_path=str(src),
        path_in_repo=f"checkpoints/{tag}",
        repo_id=repo_id,
        repo_type="model",
        commit_message=msg,
    )
    return str(commit.oid)
