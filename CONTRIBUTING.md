# Contributing

Thank you for your interest in contributing to fauna-lab. Bug reports, fixes, improvements and
documentation are all welcome.

## Reporting bugs and requesting features

Use the GitHub issue tracker. Check the existing open and recently closed issues first. A useful
report includes:

- the config and command you ran, and what you expected to happen;
- the full error output;
- your environment: Docker image or uv environment, GPU and driver version, and any local changes.

Report security issues as described in [SECURITY.md](SECURITY.md), not in a public issue.

## Pull requests

1. Work against the latest `main`, and check the open pull requests so you don't duplicate work.
   For a large change, open an issue first to discuss it.
2. Keep the change focused on one thing; don't reformat unrelated code.
3. Run the checks that CI runs, which need no GPU:

   ```bash
   just lint    # ruff check and ruff format --check
   just test    # the unit tests
   ```

   CI also builds the Docker image; check a change to `docker/` with `just build`. If you change
   `pyproject.toml`, regenerate the lock with `just lock`. A change to training, running or
   exporting should also pass `just smoke`, which needs an NVIDIA GPU.
4. Sign off every commit (see below), then open a pull request and respond to review comments.

## Developer Certificate of Origin

Every commit must be signed off to certify that you wrote it or otherwise have the right to submit
it under this project's license, as set out in the
[Developer Certificate of Origin](https://developercertificate.org/). Add the sign-off with
`git commit -s`, which appends a line with your name and email:

```
Signed-off-by: Your Name <you@example.com>
```

## Licensing

See [LICENSE](LICENSE) and [NOTICE](NOTICE). Contributions are licensed under the Apache License
2.0, except contributions to `assets/`, which are licensed under the Creative Commons Attribution
4.0 International license (see [assets/LICENSE](assets/LICENSE)).

## Code of Conduct

This project has adopted the [Amazon Open Source Code of Conduct](CODE_OF_CONDUCT.md).
