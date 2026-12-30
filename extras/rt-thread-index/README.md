# RT-Thread package index entry

These files register SEFR in the RT-Thread package index
([RT-Thread/packages](https://github.com/RT-Thread/packages)). They are not part of the
library.

To add the package to the index:

1. Tag a release in this repository (`1.0.0`, matching `VER_SHA` in `package.json`).
2. In a fork of RT-Thread/packages, copy `ai/sefr/` to `ai/sefr/`.
3. Add this line before `endmenu` in `ai/Kconfig`:

   ```
   source "$PKGS_DIR/packages/ai/sefr/Kconfig"
   ```

4. Open a pull request. The index CI checks the JSON, that the URL and the tag exist,
   and that the Kconfig is sourced.

For a new version, add a `site` entry to `package.json` and a choice to the Kconfig.
