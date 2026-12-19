# Blueprint's pages, held back

Blueprint is not offered for now (see `OFFERED` in `src-tauri/src/blueprint.rs` and `held` in `scripts/build-plugins.mjs`), so its pages are not on the site. They are kept here as they were:

- `docs-blueprint.html`: the guide's page, which was `website/docs/blueprint.html` (it uses `{{blueprint:operations}}` and `{{blueprint:functions}}`, which `scripts/build-site.mjs` still fills in).
- `pro-section.html`: the section of `website/pro.html`, which followed the tour.

When Blueprint comes back, change the sample in `pro-section.html` first: it names a data vendor's table and columns, and the site shows only made-up data.
