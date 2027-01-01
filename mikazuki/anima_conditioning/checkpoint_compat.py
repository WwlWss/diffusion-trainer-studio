"""Precisely scoped v1 checkpoint compatibility with the PR #78 training runtime."""

# _cache_key hashes all var_*.py files, even for a storage-only change. Pin
# both sides of the audited transition here, outside that glob. The raw bytes
# of anima_runtime.py differ on LF and CRLF checkouts. Do not normalize them
# or accept arbitrary earlier revisions. Staging still uses its actual key.
_V1_EQUIVALENT = {
    "eee6d878c359bb36": "cbcf4de60f359486",  # LF, e8f55f2
    "1654c48eccdb77cf": "b9db96c07ef7535c",  # CRLF, e8f55f2
}


def checkpoint_runtime(runtime, layout):
    """Keep the existing v1 task identity only for this exact pair of builds."""
    if layout == "v1":
        return _V1_EQUIVALENT.get(runtime, runtime)
    return runtime
