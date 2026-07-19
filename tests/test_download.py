"""
tests/test_download.py
----------------------
Newer huggingface_hub rejects legacy canonical dataset names ("wikitext")
with HfUriError — every entry in DATASET_OPTIONS must be a fully
qualified namespace/name repo id. No network needed to pin this.
"""

from data.download import DATASET_OPTIONS


def test_dataset_options_use_fully_qualified_repo_ids():
    for key, (name, _config) in DATASET_OPTIONS.items():
        assert "/" in name, (
            f"DATASET_OPTIONS[{key!r}] uses legacy name {name!r} — "
            "the HF Hub now requires 'namespace/name' repo ids"
        )
