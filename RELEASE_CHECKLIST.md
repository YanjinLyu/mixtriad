# Main branch update checklist

The package version remains 1.1.2. The original tag and Zenodo archive refer to the earlier source tree.

1. Merge the updated files into the existing repository and retain unchanged files.
2. Check the GitHub Actions results. On Linux, verify the files with `sha256sum -c MANIFEST.sha256`.
3. Follow [the replication instructions](validation/README.md) in a clean environment.
4. Record the full commit SHA for citations. Use the commit permalink and the source archive for that commit.
