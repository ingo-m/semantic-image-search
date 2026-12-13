# Local semantic image search

Search your own photo folder by describing what is in a photo ("computer
keyboard", "dog in the snow"), or find photos similar to one you click. Model
inference, embeddings and thumbnails all stay on this machine.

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

## Set up the environment

Create conda env containing pipenv:
```bash
conda create -y -n py-image-search -c conda-forge pipenv python=3.13
```

Install python packages using pipenv:
```bash
conda activate py-image-search

cd ~/github/semantic-image-search  # Path to this repo

pipenv remove  # pipenv might not resolve otherwise
pipenv lock --clear
pipenv install --system  # Install in conda env instead of new pipenv env
```

The first run downloads the model (about 4.5 GB) into the Hugging Face cache.

## Usage

Index the photo folder. The first run embeds every photo; after that, only new
and changed photos are processed, and deleted ones are removed:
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
| `--root` | `SIS_PHOTO_ROOT` | `/media/john/wd_m2_ssd_1tb/Dropbox/Fotos` |
| `--data-dir` | `SIS_DATA_DIR` | `data/` in this repo |
| `--model` | `SIS_MODEL` | `google/siglip2-so400m-patch16-384` |

Command line options go before the subcommand, e.g.
`python -m semantic_image_search --root ~/Pictures index`. One data folder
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
