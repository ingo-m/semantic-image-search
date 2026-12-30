# Local semantic image search

Search your own photo folder by describing what is in a photo ("computer
keyboard", "dog in the snow"), or find photos similar to one you click. Model
inference, embeddings and thumbnails all stay on this machine.

![Demo: searching for "computer keyboard", then finding similar photos](demo.gif)

- **Model:** [SigLIP 2](https://huggingface.co/google/siglip2-so400m-patch16-384)
  (`google/siglip2-so400m-patch16-384`) embeds images and text into one shared
  space. It runs in fp16 on the GPU, using about 3 GB of VRAM.
- **Storage:** one SQLite file holds paths, dates, sizes and the fp16 embeddings.
  Thumbnails are WebP files. Both live in `data/` in this repo, which is
  gitignored.
- **Search:** exact cosine similarity against all embeddings, held as one matrix
  on the GPU. For about 75k photos a query takes a few milliseconds, so no
  approximate index is needed.
- **UI:** a local web app (FastAPI + plain JavaScript) at http://127.0.0.1:8000.

## Installation

You need Linux and Python 3.12 or newer (developed with 3.13). An NVIDIA GPU
with a recent driver is strongly recommended: without one the app falls back to
the CPU, where indexing is much slower.

Get the code:
```bash
git clone https://github.com/ingo-m/semantic-image-search.git
cd semantic-image-search
```

Then install the dependencies with **either** pip or conda + pipenv.

### Option 1: pip

Check your version with `python3 --version`. Ubuntu 22.04 ships Python 3.10,
which is too old; install a newer Python there or use option 2.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

This includes PyTorch with its CUDA libraries, so expect a download of several
GB. Activate the environment (`source .venv/bin/activate`) in every new
terminal before running the commands below.

### Option 2: conda and pipenv

Create conda env containing pipenv:
```bash
conda create -y -n py-image-search -c conda-forge pipenv python=3.13
```

Install python packages using pipenv:
```bash
conda activate py-image-search

pipenv remove  # pipenv might not resolve otherwise
pipenv lock --clear
pipenv install --system  # Install in conda env instead of new pipenv env
```

### Model download and Hugging Face token

The first run downloads the model (about 4.6 GB) from Hugging Face into
`~/.cache/huggingface`. After that, it is loaded from there.

**No Hugging Face account or token is required**, because the model is public.
You may see a warning about unauthenticated requests, which you can ignore. A
token only gives you higher rate limits and possibly faster downloads. To use
one, create a token with *Read* access at
https://huggingface.co/settings/tokens and log in once:
```bash
hf auth login
```

Alternatively, set it as an environment variable: `export HF_TOKEN=hf_...`.
Never commit a token to the repo.

## Usage

Run all commands from the repo folder. First, index your photo folder (replace
`~/Pictures` with yours). This embeds every photo:
```bash
python -m semantic_image_search --root ~/Pictures index
```

The photo folder is remembered, so later you can leave out `--root`. Run this
after adding photos; it only processes new and changed ones, and removes
deleted ones:
```bash
python -m semantic_image_search index
```

Start the web app, then open http://127.0.0.1:8000:
```bash
python -m semantic_image_search serve
```

You can also index from the web app with the **Re-index** button.

### Searching

- Type a description. Results update as you type, best match first.
- Exclude things with a minus: `beach -people`, `mountains -"ski lift"`.
- Click a photo to view it. Then use ← → to move between photos, **S** (or
  *Find similar*) for image-to-image search, and Esc to close.
- Drop or paste an image from anywhere to find photos similar to it.
- **Folders** chooses which top-level folders of the photo folder are searched,
  e.g. include `2023` but leave out `2024`. Hover over a folder and click
  *only* to search just that one. The choice is saved in the browser and stays
  in place between visits. New top-level folders are included automatically.
- Narrow results to a subfolder with **Path** (e.g. `2019/Rom`) and to a
  capture date range with **From** / **To** (`2019`, `2019-06` or
  `2019-06-15`).
- With an empty search box, photos are shown newest first.
- Press `/` to jump to the search box. The search is kept in the URL, so the
  browser's back button works and searches can be bookmarked.

### Settings

Pass these on the command line or set the environment variables:

| Option | Environment variable | Default |
| --- | --- | --- |
| `--root` | `SIS_PHOTO_ROOT` | the folder that was indexed first |
| `--data-dir` | `SIS_DATA_DIR` | `data/` in this repo |
| `--model` | `SIS_MODEL` | `google/siglip2-so400m-patch16-384` |

Command line options go before the subcommand, e.g.
`python -m semantic_image_search --data-dir ~/photo-index serve`. Use the same
`--data-dir` and `--model` for `index` and `serve`. One data folder
belongs to one photo folder. If you change the model, the next `index` run
re-embeds every photo with the new model.

Indexed file types: JPEG, PNG, HEIC/HEIF, WebP, GIF, BMP, TIFF and PSD. Videos
and RAW files are skipped. Files that fail to load are recorded and skipped
until they change.

## Development

```bash
python -m pytest
```

The tests use a tiny fake embedder, so they need neither the GPU nor the
model. `scripts/compare_models.py` compares models on a sample of your photos.
It reports how well a text query finds a folder of known positives, and saves
contact sheets of the top results.

Code is formatted with `black`.

Dependencies are managed in the `Pipfile`. After changing them, update the
lock file and export it for pip users:
```bash
pipenv lock
pipenv requirements > requirements.txt
```

## License

[MIT](LICENSE). The SigLIP 2 model is not part of this repo; Google publishes it
under the Apache 2.0 license.
