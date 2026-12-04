# Testing downstream repositories

Repositories that depend on PorePy can be registered so that their integration
tests run automatically against PRs into PorePy's `develop` branch. This page
describes how it works and how to register a new repository.

## How it works

1. A PR into `develop` that changes `src/porepy/**`, `pyproject.toml`, or the
   setup files (`.github/workflows/trigger-downstream-tests.yml`,
   `.github/downstream-repos.json`) starts the workflow
   [trigger-downstream-tests.yml](workflows/trigger-downstream-tests.yml).
2. The PorePy workflow reads [downstream-repos.json](downstream-repos.json) and, for
   each listed repository in that file, triggers a downstream workflow which lives in that
   repository (using `gh workflow run`; technically, the downstream workflow is
   triggered by `workflow_dispatch`). PorePy passes the PR's head SHA and number as
   inputs to the downstream workflow.
3. The downstream workflow installs that PorePy version, runs its own tests, and
   automatically reports back as a comment on the PorePy PR that triggered the run.

The dispatch is fire-and-forget: a green run of the PorePy workflow only means that the
dispatch succeeded, not that the downstream tests passed. A failed downstream test will
show up in the Actions logs of the respective repository. Downstream failures do not
block merging. PRs from forks and from Dependabot are skipped, since they have no access
to the required secret.

## Adding a downstream repository

### 1. Add a dispatchable workflow to the downstream repository

The downstream workflow lives in the downstream repository, not in PorePy, and must be
triggered by `workflow_dispatch` so that PorePy can start it remotely. It must accept
the following inputs (see the working examples in
[mpxa](https://github.com/pmgbergen/mpxa/blob/main/.github/workflows/porepy-integration-test.yml)
and
[porepy-iterative-solvers](https://github.com/pmgbergen/porepy-iterative-solvers/blob/develop/.github/workflows/porepy-integration-test.yml)):

| Input | Meaning |
|---|---|
| `porepy_ref` | PorePy branch to check out if `porepy_sha` is empty |
| `porepy_sha` | PorePy commit to check out; takes precedence over `porepy_ref` |
| `porepy_pr_number` | PorePy PR to comment on; empty means no comment |
| `trigger_event` | What triggered the dispatch (informational) |

The downstream workflow should:

- check out and install PorePy at `porepy_sha` or `porepy_ref`, then run the
  repository's tests;
- if `porepy_pr_number` is set, report the result as a comment on that PorePy
  PR, using the token in the secret `DOWNSTREAM_DISPATCH_PAT`:
  - the comment starts with a hidden marker unique to the repository, e.g.
    `<!-- downstream-ci-comment: mpxa -->`, so it can be found again;
  - a failure creates the comment, or edits it if it exists;
  - a pass only edits an existing comment (to a success message), and never
    creates one;
  - a cancelled run does not comment;
- use a concurrency group keyed on the tested SHA, so that a new commit cancels
  the previous run.

The simplest approach is to copy one of the examples and adapt the install and
test steps.

### 2. Merge the workflow to the downstream repository's default branch

`workflow_dispatch` only works for workflow files that exist on the branch given
in `ref` (below), and a newly added workflow is only dispatchable once it is on
the default branch. Do this before registering the repository in PorePy.

### 3. Register the repository in PorePy

Add an entry to [downstream-repos.json](downstream-repos.json):

| Field | Meaning |
|---|---|
| `name` | Label of the job in the Actions UI |
| `owner`, `repo` | The downstream repository on GitHub |
| `workflow_file` | File name of the dispatched workflow, in `.github/workflows` |
| `ref` | Branch of the downstream repository the workflow runs on; normally its default branch, and it must contain `workflow_file` |

No changes to the PorePy workflow are needed.

### 4. Grant access (requires a `pmgbergen` organization admin)

The cross-repository dispatch and the comments use the fine-grained personal
access token stored as the organization secret `DOWNSTREAM_DISPATCH_PAT`. For a
new repository, an admin must:

- add the repository to the token's repository list; the token needs
  *Actions: Read and write* (dispatch) and *Pull requests: Read and write*
  (comments), and if the comment calls return 403, also *Issues: Read and write*;
- add the repository to the visibility list of the organization secret, so the
  downstream workflow can read it.

The token expires; renewing it is a manual task.

### 5. Test

Run the downstream workflow manually from its Actions tab (*Run workflow*) with
`porepy_ref=develop` and the other inputs empty; the tests should run and no
comment should be attempted. Then open a PorePy PR touching `src/porepy` and
check that the downstream run starts on the PR's head SHA.

## Debugging

- Dispatch errors (token scope, wrong `workflow_file` or `ref`) fail the
  `Dispatch <name>` job of the PorePy workflow.
- Test failures and missing comments are found in the downstream repository's
  run.
