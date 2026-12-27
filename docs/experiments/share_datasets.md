# Making the datasets reachable from the analysis sandbox (GitHub)

The analysis sandbox cannot reach `huggingface.co` but can reach GitHub (`github.com`, `codeload.github.com`, release
assets). Mirror the two Hub datasets there; read them back with `fetch_datasets.py --from-github`.

## One command

On a machine that can reach huggingface.co, from the project folder (needs push access to its GitHub origin):

```bash
make datasets-branch    # creates the branch `datasets` of this repository, or updates it
# options: BRANCH=data TEXT_ROWS=20000 REMOTE=https://github.com/<user>/<repo>.git
```

It downloads `ffurfaro/keep-it-simple` and `ffurfaro/keep-it-simple-multimodal`, re-shards them into parquet files under
GitHub's 100 MB limit, and pushes as a branch with independent history. Rerunning clones the branch, replaces content,
commits only if something changed and pushes fast-forward. `.datasets-branch/` and `data/` are git-ignored; git uses
your own credentials. Defaults: remote = origin, branch = `datasets`, all rows (~546 MB); `TEXT_ROWS=20000` keeps ~16 MB
of text, enough for the checks.

## Import from anywhere

```python
from kairos.hf_data import load_github_datasets

ds = load_github_datasets("fabienfrfr/Kairos@datasets")  # caches the branch zip once into ~/.cache/kairos/datasets
ds["text"], ds["multimodal"]   # datasets.Dataset objects with the columns of the Hub versions
```

In a training config (`configs/pretrain_sample_github.yaml` does this): `hf_data.github: fabienfrfr/Kairos@datasets`
(or `archive_url`). To local folders: `python scripts/data/fetch_datasets.py --from-github <user>/<repo>[@branch]`;
`refresh: true` re-downloads after an update. The repo must be public (the download uses `codeload.github.com` without
credentials); `HF_TOKEN` is only needed for private or gated source repos. Any environment with the project installed
can use it, so it also works where the Hub is blocked.

## Caveats

- **Licence**: both cards say MIT, but the multimodal data comes from third-party sources (Flickr8k, AudioCaps,
  Molmo2-VideoCapQA, nuScenes-mini, MotionSense, PixelBytes-OptimalControl, COCO detection; see
  `scripts/pretrain/readme_multimodal.md`). A public repo republishes them — keep their terms in mind.
- **Size and Git LFS**: ~546 MB total; plain git is enough because re-sharding keeps files under 100 MiB. LFS is not
  needed and unreachable from the sandbox (`media.githubusercontent.com` does not resolve).
- **>~1 GB**: use `--zip`, publish as a GitHub Release (`gh release create v1 ../kairos-data.zip`), fetch with
  `--archive-url <asset url>`.
- Step-by-step variant (separate repository, manual push): `scripts/data/mirror_datasets_to_github.py --help`. Re-sharding,
  limits check, commit and archive extraction are covered by `tests/test_mirror_datasets_script.py`; the Hub download
  itself is unverified (the sandbox has no access).