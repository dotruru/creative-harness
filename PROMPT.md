Read CLAUDE.md, then docs/design.md, then the plan at docs/superpowers/plans/2026-11-28-creative-harness.md.

Build the creative harness by following the plan task by task, in order, starting with Task 1. For each task: write the failing tests from the plan, run them and confirm they fail, implement to the exact interfaces in the task's Interfaces block, run the tests until they pass, then commit. Don't skip ahead, and don't change an interface without telling me why.

Setup first: create a Python 3.11+ virtualenv in .venv, a pyproject.toml with the plan's tech stack, a .gitignore (include .venv, .env, runs/, model caches), and a .env.example with FAL_KEY. Check that ffmpeg is installed (brew install ffmpeg if not). This is an Apple Silicon Mac, so use the mps device for torch where available.

Run every unit test with HARNESS_FAKE=1. Mark tests that download models as slow and run those separately once the fast ones pass.

After every 3 tasks, stop and give me a short status: what's done, test results, anything you decided that the plan left open. If something in the plan is wrong or impossible, stop and tell me rather than working around it.
