"""Resume strength search and qualification of the current export from its committed RAW."""

from regime import run_locked

if __name__ == "__main__":
    run_locked(provider=globals().get("training_provider"), verify_saved=True)
