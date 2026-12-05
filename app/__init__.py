from pathlib import Path

from dotenv import load_dotenv

# Always load repo-root .env (cwd may differ when using `uv run` / IDE).
load_dotenv(Path(__file__).resolve().parent.parent / ".env")
