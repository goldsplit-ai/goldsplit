"""Miner-side submission: bind a bundle to a URL and commit it on chain.

The miner's on-chain footprint is one timelock commitment carrying
``{"v":1,"h":content_hash,"u":url}``.
"""

from __future__ import annotations

from pathlib import Path

from goldsplit.bundle_hash import content_hash
from goldsplit.chain import post_reveal_commitment
from goldsplit.chain.payload import encode_payload


def submit_bundle(
    subtensor,
    wallet,
    netuid: int,
    bundle_dir: str | Path,
    url: str,
    *,
    blocks_until_reveal: int = 10,
    dry_run: bool = False,
) -> dict:
    """Hash the bundle and commit the submission payload on chain."""
    ch = content_hash(bundle_dir)
    data = encode_payload(ch, url)
    result = post_reveal_commitment(
        subtensor,
        wallet,
        netuid,
        data,
        blocks_until_reveal=blocks_until_reveal,
        dry_run=dry_run,
    )
    return {
        **result,
        "content_hash": ch,
        "payload": data,
    }
