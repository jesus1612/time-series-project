"""Product limits for the Shiny app (ingestion)."""

# Maximum upload size before pandas read; aligns with diagrams/01-ingesta spec.
MAX_UPLOAD_FILE_BYTES = 500 * 1024 * 1024

# Browser → server temp copy when user picks a CSV in "CSV grande" mode (Finder / file dialog).
# Manual absolute path bypasses this limit. Tune down for untrusted deployments.
HEAVY_LOCAL_FILE_MAX_BYTES = 20 * 1024 * 1024 * 1024
