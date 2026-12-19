# Contributing

## Checks

CI runs these; run them locally before pushing:

```shell
cargo fmt --all --check
cargo clippy --all-targets -- -D warnings
cargo test
```

`tests/e2e/run.sh` records from a real RTSP server without needing a camera:
it runs [MediaMTX](https://github.com/bluenviron/mediamtx) in a container
(podman or docker), publishes a synthetic H.264 + AAC stream to it with
ffmpeg, records it over TCP and UDP, and checks the files, including the
timing records. It needs ffmpeg (with libx264) and python3 and takes about
half a minute. CI runs it too; run it locally before a release.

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

## Third-party licenses

`THIRD-PARTY-LICENSES` collects the license texts of the dependencies and is
bundled into every release archive. If you add, remove, or upgrade a
dependency (Dependabot PRs included), regenerate it with
[cargo-bundle-licenses](https://crates.io/crates/cargo-bundle-licenses):

```shell
cargo bundle-licenses --format yaml --prefer MIT --previous THIRD-PARTY-LICENSES --output THIRD-PARTY-LICENSES
```

`--previous` carries over license texts that were filled in by hand because
the published crate ships none: `hex-slice` (its repository is gone, so the
text is the standard MIT license with the author from its `Cargo.toml`),
`jni`, `jni-macros`, `jni-sys-macros`, `mp4ra-rust`, `ndk-context`, `r-efi`
(its `AUTHORS` file), `retina` and `valuable`, each from upstream at the
matching release tag. If the output contains `NOT FOUND` for another crate,
fill it in the same way. CI rejects the file if it has a `NOT FOUND` entry or
is missing a dependency.

## Release process

Releases are automated with [release-plz](https://release-plz.dev) and
[cargo-dist](https://axodotdev.github.io/cargo-dist/):

1. Every push of a releasable commit to `main` makes release-plz open (or
   update) a release PR that bumps the version and updates `CHANGELOG.md` from
   the Conventional Commits since the last release. Do not edit the package
   version or released changelog entries by hand.
2. Merging that PR makes release-plz publish the crate to crates.io and push
   a `vX.Y.Z` tag.
3. The release-plz workflow then dispatches the cargo-dist workflow
   (`.github/workflows/release.yml`) for that tag. It builds the binaries for
   Linux, macOS and Windows and creates the GitHub release with them and the
   installer scripts attached. To redo a release's binaries, run that
   workflow by hand from the Actions tab with the tag as input.

`release.yml` is generated: after changing `dist-workspace.toml` or upgrading
cargo-dist, run `dist generate` instead of editing it by hand.

The crate is published together with the committed `Cargo.lock`, which is
what `cargo install retina-record --locked` builds with.

One-time setup:

- On crates.io, configure crate `retina-record` with a trusted publisher for
  repository `strawlab/retina-record`, workflow `release-plz.yml`, and
  environment `release`.
- On GitHub, create the `release` environment and restrict it to the `main`
  branch, and in the repository's Actions settings allow GitHub Actions to
  create pull requests.
- Optionally, add a repository secret `RELEASE_PLZ_TOKEN`, a fine-grained
  token with Contents and Pull requests write access, so that CI also runs on
  the release PR. Without it, the workflow falls back to `GITHUB_TOKEN`.
