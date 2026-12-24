# Versions

Gufo follows Semantic Versioning, so a version number tells you whether an
upgrade can break your setup. This page explains what counts as breaking,
where releases are published and how to follow them.

## What a version promises

The promise covers the documented command line, HTTP API and public Nix flake
outputs. A change is **breaking** when something these pages document stops
working without a change on your side.

Before 1.0.0:

- fixes and speedups raise the patch version: 0.31.0 to 0.31.1;
- new features and breaking changes raise the minor version: 0.31.1 to 0.32.0.

After 1.0.0, breaking changes raise the major version. The
[changelog](../CHANGELOG.md) lists every release and marks breaking changes.

Extensions have a separate version; see the
[extension API](extension-api.md#versions).

## Where releases go

| Channel | Tags | Contents |
| --- | --- | --- |
| [GitHub releases](https://github.com/gufo-org/gufo/releases) | `vX.Y.Z` | Source, the Debian packages, the Linux archive and the Windows ZIP |
| [APT repository](https://github.com/gufo-org/apt#install) | `X.Y.Z-1`, `X.Y.Z-1deb14` | Releases, as the `gufo` package for Debian 13 and Debian 14 |
| [AUR package](https://aur.archlinux.org/packages/gufo) | `X.Y.Z-1` | Releases, as the community-maintained `gufo` package, updated after each release is published; a recipe fix raises the last number |
| Container images | `X.Y.Z`, `X.Y`, `latest` | Releases; `latest` is the newest |
| Container images | `edge` | Development builds, updated daily |
| Nix flake | `github:gufo-org/gufo/vX.Y.Z` | Any release or revision |

A released version never changes. Development builds report their exact Git
revision in `gufo --version`, so a bug report says what ran.

## Follow releases

Every GitHub release opens with a short summary of its new models, speedups,
fixes and breaking changes. To hear about new releases:

- **Feed:** add `https://github.com/gufo-org/gufo/releases.atom` to any RSS
  or Atom reader. Each entry carries the summary and the full release notes.
- **GitHub:** on the [repository](https://github.com/gufo-org/gufo), choose
  **Watch**, then **Custom**, then **Releases**.
- **X:** follow [@gufoengine](https://x.com/gufoengine).
- **Reddit:** [search for Gufo](https://www.reddit.com/search/?q=gufo) to
  find release posts and discussion.

## Which documentation to read

[gufo.blog/docs](https://gufo.blog/docs) keeps two kinds of versions, and the
version picker switches between them:

- the **ten newest releases**, each frozen as it was released; `/docs` opens
  the newest one;
- a **development** version that follows `main`, like the repository's `docs/`
  folder, and can describe features no release has yet.
