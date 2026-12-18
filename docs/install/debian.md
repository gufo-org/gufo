# Debian package

Install Gufo on Debian 13 (trixie) from its APT repository, which serves every
release; `apt upgrade` installs new ones.

[Prepare the host](host.md) first. With
[AMD's ROCm 10.1 repository](https://rocm.docs.amd.com/projects/install-on-linux/en/latest/)
set up, add [`apt.gufo.blog`](https://github.com/gufo-org/apt#install) and
install the package:

```sh
curl -fsSLo /tmp/gufo-keyring.deb https://apt.gufo.blog/gufo-archive-keyring.deb
sudo apt install /tmp/gufo-keyring.deb && sudo apt update && sudo apt install gufo
```
