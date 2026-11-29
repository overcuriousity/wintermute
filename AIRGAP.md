# Airgapped install

Wintermute talks to an LLM endpoint and to Matrix or Signal, so it needs those on the network it runs in. What works without internet access is installing it.

## What to carry across

From the release page: `wintermute-<version>-py<python>-manylinux2014_x86_64-offline.tar.gz` and `SHA256SUMS`. Check them with `sha256sum -c SHA256SUMS --ignore-missing`; build provenance: `gh attestation verify <file> --repo overcuriousity/wintermute`.

## Install

```sh
tar xzf wintermute-<version>-py<python>-manylinux2014_x86_64-offline.tar.gz
cd wintermute-<version>-py<python>-manylinux2014_x86_64-offline
python3 -m venv ~/.local/share/wintermute/venv
~/.local/share/wintermute/venv/bin/pip install --no-index --find-links wheelhouse wintermute
cp config.yaml.example ~/.config/wintermute/config.yaml   # then edit it
```

Use the same Python minor version as in the file name. Turn off `update_checker` in the config: it needs network access.

## Update and rollback

Install the newer bundle into a new venv and switch the service to it; keep the old venv to roll back.

## TLS

Wintermute's debug UI listens on loopback only. Matrix and the LLM endpoint carry their own TLS; point them at a local CA if needed.
