# PyPI releases

The `check-pr-version` job runs for pull request events targeting `master`. It compares the final `ROBERT_VERSION` in `robert/_version.py` with the current version on `master` and fails unless the pull request raises it. Intermediate version changes in the pull request do not matter. This job does not use the PyPI token.

The `publish-to-pypi` job runs only for `master`, after the core and GUI test jobs succeed. It checks PyPI and publishes a source distribution and wheel only when the final version is newer than every published `robert` release. An already published or older version fails the job.

Before enabling these jobs:

1. In CircleCI **Project Settings → Project Setup**, use a GitHub App trigger that runs for pull requests opened or pushed to and for default-branch pushes. The PR version job needs a pull request event; a push-only trigger cannot run it.
2. After the first PR build reports `check-pr-version`, make that status check required for merges into `master` in GitHub branch protection. Require PR branches to be up to date before merging so the check runs again if `master` changes. Without the required status check, a failing PR check does not block the merge.
3. In the existing `robert` project on PyPI, create an API token scoped to that project.
4. In CircleCI **Organization Settings → Contexts**, create a context named `pypi-publish`. Add the token, including its `pypi-` prefix, as `TWINE_PASSWORD`.
5. Restrict the context to this CircleCI project. Add the expression restriction `pipeline.git.branch == "master" and not job.ssh.enabled` so other branches and SSH reruns cannot access the token.

To release, change `ROBERT_VERSION` in `robert/_version.py` to a version higher than the one on `master` and merge the PR after its required check passes. The resulting `master` pipeline publishes the final version if it is also newer than the versions on PyPI. If PyPI cannot be queried, the release job fails without uploading. If the token or context is missing, the release job cannot publish.
## Tests and coverage

Until the coordinated ROBERT 2.4.0 / CheckML 1.0.0 releases are published, CI
installs the current ROBERT checkout together with the CheckML
`split-checkml-package` source branch in one pip transaction. This avoids the
published CheckML 0.1 release, whose Python range excludes 3.14, and keeps pip
from replacing the ROBERT checkout with a published backend. Release dependency
metadata is unchanged. `ROBERT_CHECKML_SOURCE` can select an exact reviewed
commit, a local source, or `checkml==1.0.0` once that release is available.
After both releases are published, restore the installer's PyPI default.

CI installs WeasyPrint 70 and its native text libraries only as test tooling for
the optional `compare_robert_versions.py` summary PDF. CheckML's report renderer
and ROBERT's declared runtime dependencies continue to use ReportLab/PyMuPDF.

The active Linux workflow has two test jobs. `build-and-test-core` runs the scientific workflows on four parallel nodes. `build-and-test-gui` runs GUI, bot and Chromium tests on two parallel nodes, with separate processes for each GUI phase. All collected tests under `tests/` and `robert/gui_easyrob/` are assigned once; the stateful CURATE through PREDICT tests stay together. The GUI job uses Xvfb and checks that Qt and WeasyPrint can render before the tests start.

`coverage-gate` waits for both test jobs, verifies that all six bins completed the entire collection without duplicates, combines their relative-path branch coverage files, and reports ROBERT's Python coverage without a minimum threshold. It also reports coverage for `robert/gui_easyrob` separately. JavaScript is exercised by Chromium smoke tests, but its lines are not included in Python coverage. The PyPI publish job still runs only on `master`, after both test jobs and the coverage job pass.

## CheckML score regression artifacts

The twenty frozen v2.2.3 examples still check every score, sub-score, warning and
raw metric with the existing strict tolerances. Explicitly documented scoring
policy corrections remain separate from the published baseline. Each core job
retains `checkml-score-comparison/<case>.json` under its test artifacts, with
published, expected and actual totals plus the complete assessments. JUnit
properties also include the score summary, even if a comparison fails. CLI
checks require the new `CheckML_` PDF naming convention.

## Codecov after the repository transfer

The GitHub and Read the Docs landing pages use the same CircleCI and Codecov badges for `TheAlegreGroup/robert` on `master`. Read the Docs includes the badge definitions from `README.md` through `docs/index.md`.

Coverage history and upload credentials must also be configured for the organization repository; updating badge URLs alone does not move the old personal repository's coverage. If Codecov shows **unknown**:

1. Open [the organization repository in Codecov](https://app.codecov.io/gh/TheAlegreGroup/robert) and enable it, granting the Codecov GitHub App access if needed.
2. Set `CODECOV_TOKEN` in the CircleCI project's environment variables using a repository token for `TheAlegreGroup/robert` or an applicable organization token. An upload token for the old personal repository may no longer apply. See [Codecov's token instructions](https://docs.codecov.com/docs/codecov-tokens).
3. Let a successful `master` pipeline upload `coverage.xml`. A feature-branch upload does not provide the `master` baseline shown by these badges.

The uploader supplies `TheAlegreGroup/robert` as the repository slug, but the token must also authorize that destination. Check the results URL printed at the end of the upload: a `jvalegre/robert` URL means the old repository token is still in use. Missing credentials or upload failures are reported in the `coverage-gate` log; the combined coverage report remains available as a CircleCI artifact.
