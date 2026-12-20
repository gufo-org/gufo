# Debian package

Install Gufo on Debian 13 (trixie) or Debian 14 (forky) from its APT
repository, which serves every release; `apt upgrade` installs new ones.

[Prepare the host](host.md) first. With
[AMD's ROCm 10.1 repository](https://rocm.docs.amd.com/projects/install-on-linux/en/latest/)
set up, add [`apt.gufo.blog`](https://github.com/gufo-org/apt#install) and
install the package:

```sh
curl -fsSLo /tmp/gufo-keyring.deb https://apt.gufo.blog/gufo-archive-keyring.deb
sudo apt install /tmp/gufo-keyring.deb
```

On Debian 14, switch the source to the `forky` suite, whose packages are built
on Debian 14:

```sh
sudo sed -i 's/^Suites: .*/Suites: forky/' /etc/apt/sources.list.d/gufo.sources
```

Then install Gufo:

```sh
sudo apt update && sudo apt install gufo
```

## Extensions

`gufo extension install` builds a module with the compilers and libraries the
package was built with. Install them with:

```sh
sudo apt install gufo-extension-sdk
```

Use the suite of your Debian release: the `trixie` package can't build
extensions on Debian 14.
