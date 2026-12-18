# Contributing

## Checks

CI runs these; run them locally before pushing:

```shell
cargo fmt --all --check
cargo clippy --all-targets -- -D warnings
cargo test
```

The lint set in `Cargo.toml` is strict. Where a lint must be silenced, use
`#[expect(lint, reason = "...")]`, never `#[allow]`, so the exception is
removed again once it is no longer needed.

## Commit messages

This repository uses [Conventional Commits](https://www.conventionalcommits.org/)
to choose release versions and generate `CHANGELOG.md` with git-cliff.

- `feat:` adds user-visible functionality.
- `fix:` corrects user-visible behavior.
- `perf:` improves performance.
- `docs:` changes packaged documentation, such as `README.md`.
- `refactor:` changes packaged code without changing behavior.
- `chore(deps):` updates a dependency.
- `type!:` or a `BREAKING CHANGE:` footer marks an incompatible change to the
  command-line interface or to the data written to `.mp4` files.
- `ci:`, `test:`, `style:`, `build:`, and other `chore:` commits do not trigger a release.

An optional scope may identify the affected area, for example
`fix(sei): encode payloadSize correctly at multiples of 255`. Keep the subject
imperative, lowercase, and free of a trailing period. When using squash merge,
make the pull request title follow the same format because it becomes the
commit subject.

## Release process

`retina-record` is a binary that is distributed through crates.io, so users
install it with `cargo install retina-record --locked`. The committed
`Cargo.lock` is published with the crate and is what `--locked` builds with.

Pushing a releasable commit to `main` creates or updates a release PR. Merging
that PR publishes the crate to crates.io, creates a `vX.Y.Z` tag, and creates a
GitHub release. Do not edit the package version or released changelog entries
by hand.

Configure crate `retina-record` on crates.io with a trusted publisher for
repository `strawlab/retina-record`, workflow `release-plz.yml`, and environment
`release`. Restrict the GitHub `release` environment to the `main` branch. In
the repository's Actions settings, allow GitHub Actions to create pull requests.
A repository secret named `RELEASE_PLZ_TOKEN` is optional; configure it as a
fine-grained GitHub token with Contents and Pull requests write access if CI
should run automatically on the release PR. Without it, the workflow falls back
to `GITHUB_TOKEN`.
