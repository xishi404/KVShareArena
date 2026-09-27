# Website deployment

The website is the `leaderboard/` directory. `.github/workflows/pages.yml` publishes it with GitHub
Pages on every push to `main`; the repository's Pages source is GitHub Actions. No
secrets are needed. The workflow publishes only `leaderboard/`; code and data stay in the repository.

To update the results:

1. Review the new result files first.
2. Edit `leaderboard/leaderboard.json`.
3. Run `python tools/build_site.py` to regenerate `leaderboard/leaderboard_data.js`.
4. Run the checks in `.github/workflows/checks.yml`.
5. Commit both data files.

Deployment does not run experiments or admit unreviewed results.
