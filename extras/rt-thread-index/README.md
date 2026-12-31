# RT-Thread package index entry

These files register SEFR in the RT-Thread package index
([RT-Thread/packages](https://github.com/RT-Thread/packages)). They are not part of the
library. They were submitted in
[RT-Thread/packages#2072](https://github.com/RT-Thread/packages/pull/2072).

To add the package to the index:

1. Tag a release in this repository (`1.0.0`). The `v1.0.0` entry in `package.json`
   points at the zip GitHub makes for that tag.
2. In a fork of RT-Thread/packages, copy `ai/sefr/` to `ai/sefr/`.
3. Add this line before `endmenu` in `ai/Kconfig`:

   ```
   source "$PKGS_DIR/packages/ai/sefr/Kconfig"
   ```

4. Open a pull request. The index CI checks the JSON, that each URL answers, that the
   `VER_SHA` of a `.git` URL is a branch or a full commit SHA, and that the Kconfig is
   sourced. A tag name in `VER_SHA` fails that check, which is why fixed versions use
   the tag's zip with `VER_SHA` set to `NULL`.

For a new version, add a `site` entry like the `v1.0.0` one (URL
`https://github.com/hamidkm9/sefr-c/archive/refs/tags/X.Y.Z.zip`, filename
`sefr-c-X.Y.Z.zip`) and a choice to the Kconfig.
