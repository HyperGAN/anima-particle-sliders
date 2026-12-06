"""Frozen-input compatibility for revisions with identical teacher and panel preparation."""
def previous_materializer(panels_sha256):
    # This exact revision adds cross-volume render copies and receipt reuse. The original
    # prepared.json remains authoritative for the inputs used by an earlier A/B arm.
    if panels_sha256 == "99e31f56cdd2c5db30c586c86586a7dd3062da563de6d53e8e79cc6db84e6668":
        return "0773f15ae3c1504f0d977dd8daedd28a7e68eb4e2396bd97a30c5eaecbbeae5d"
    return None
