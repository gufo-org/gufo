# Model files and downloads

Choose when models download, clean up the model directory, and set the proxies
and certificates that `gufo serve`, `gufo model`, `gufo extension` and
`gufo eval` use for downloads.

## When models download

`gufo serve` [downloads a missing model](../models/README.md#model-files) before
it starts; `--no-download` makes that an error. Run `gufo model install ID`
beforehand when:

- a [service](../service.md) or another supervisor expects the server within
  minutes;
- the server can't write to the model directory or has no network;
- you use `gufo chat`, `prompt`, `bench` or another command, which don't
  download;
- you want an optional component (`--component ROLE`).

Two processes never download at once: the second waits for the first and uses
its files. A download that stops, or that `Ctrl+C` or `SIGTERM` ends, resumes
the next time.

## Cleaning model files

`gufo model clean` lists what in the [model directory](../models/README.md#model-files)
no installed model needs: unused files, partial downloads and leftovers of
interrupted installs. It deletes nothing until you add `--delete`, and even then
it leaves to you any entry `gufo model` did not write, such as weights you
copied there. Hidden entries are neither listed nor deleted.

```sh
gufo model clean                               # list
gufo model clean --keep qwen3-asr              # also list every other installed model
gufo model clean --keep qwen3-asr --delete     # delete what that lists
```

`--keep ID` takes an installed model or one an extension offers; repeat it for
each model. An ID that is neither makes the command fail without deleting
anything.

> **Warning:** `--delete` with `--keep` removes every installed model you did
> not name. The [scheduled NixOS sync](../install/nix.md#scheduled-models-on-nixos)
> does the same with `clean = true;`. Give it its own model directory if people
> or other tools install models there.

## Proxies and certificates

`gufo eval`, `gufo model` and `gufo extension` read proxies as curl does:
`http_proxy` for `http://` servers (`HTTP_PROXY` is ignored except on Windows,
where variable names ignore case), `https_proxy` or `HTTPS_PROXY` for
`https://` servers, then `all_proxy` or `ALL_PROXY`, and skip hosts listed in
`no_proxy` or `NO_PROXY`. `http://` and SOCKS5 proxies work: `socks5://`
resolves names locally and `socks5h://` leaves that to the proxy. SOCKS4 and
HTTPS proxies fail with `proxy_unsupported`. The server fetches image URLs
without a proxy.

HTTPS servers are verified against `NIX_SSL_CERT_FILE` when it is set,
otherwise `SSL_CERT_FILE` or `SSL_CERT_DIR`, otherwise the system's
certificates.
