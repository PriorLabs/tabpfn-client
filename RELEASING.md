# Releasing

A release takes two people: one opens the release PR and starts the publish
run, another reviews the PR and approves the upload to PyPI.

1. Open the release PR from a branch named `release/v<version>`:

   ```bash
   git switch -c release/v0.12.0 origin/main
   uv lock --check
   uv version 0.12.0 --no-sync
   uvx towncrier==25.8.0 build --version 0.12.0 --yes
   git commit -am "Release v0.12.0"
   git push -u origin release/v0.12.0
   gh pr create --title "Release v0.12.0" --body "Release v0.12.0."
   ```

   The diff must hold only the new version in `pyproject.toml` and `uv.lock`,
   the new section in `CHANGELOG.md`, and the removed fragments. If `uv.lock`
   changes anywhere else, your `uv` is not the version that `linters.yaml`
   pins.

   The branch name matters only to `check-changelog.yml`, which does not ask
   a release branch for a changelog fragment.

2. Get the PR reviewed and merged.

3. Start the publish run from `main`:

   ```bash
   gh workflow run release-publish.yml --ref main
   ```

   The run reads the version from `pyproject.toml` and stops if the tag
   `v<version>` already exists. It uploads to TestPyPI, installs the result
   from there to verify it, and then waits.

   If the run fails after the TestPyPI upload, re-run its failed jobs. A new
   run for the same version stops at TestPyPI, which already holds that
   version. Release a fix under the next version.

4. A reviewer of the `pypi` environment, other than the person who started the
   run, approves the deployment. The run then uploads to PyPI, verifies the
   install, and creates the `v<version>` tag and the GitHub release.
