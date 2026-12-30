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
the CPU, where indexing is much slower. For AMD GPUs, see
[AMD GPU (experimental)](#amd-gpu-experimental).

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

### AMD GPU (experimental)

This has not been tested on an actual AMD GPU yet, so feedback is welcome. It needs
Linux, an AMD GPU supported by ROCm (e.g. Radeon RX 7900 XTX) and the regular AMD
graphics driver. ROCm itself does not have to be installed: PyTorch brings its own copy.

Same as option 1 (pip) above, but install `requirements-amd.txt` instead of
`requirements.txt`. It contains the ROCm build of PyTorch, a download of several GB:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-amd.txt
```

In the fish shell, activate with `source .venv/bin/activate.fish` instead.

Check that PyTorch finds the GPU. This should print its name (the word `cuda` is
correct, AMD GPUs use the same PyTorch functions):
```bash
python -c "import torch; print([torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])"
```

- **The list is empty:** the app would run on the CPU, which is slow. Your user may not
  have access to the GPU. Run `sudo usermod -aG render,video $USER`, then log out and in
  again.
- **The list has several GPUs:** the app uses the first one. If that is the small GPU
  built into the CPU, select the other one by running `export HIP_VISIBLE_DEVICES=1`
  before the commands below.

Then continue with the steps below. For a first test, index a small folder into a
separate data folder and see if the search results make sense:
```bash
python -m semantic_image_search --data-dir data/amd-test --root ~/Pictures/some-folder index
python -m semantic_image_search --data-dir data/amd-test serve
```

### Model download and Hugging Face token

The first run downloads the model (about 4.6 GB) from Hugging Face into
`~/.cache/huggingface`. After that, it is loaded from there.

No Hugging Face account or token is required, because the model is public. You may see a
warning about unauthenticated requests, which you can ignore. A token only gives you
higher rate limits and possibly faster downloads. To use one, create a token with read
access at https://huggingface.co/settings/tokens and log in once:
```bash
hf auth login
```

Alternatively, set it as an environment variable: `export HF_TOKEN=hf_...`.

## Usage

Run all commands from the repo folder. First, index your photo folder (replace
`~/Pictures` with yours). This embeds every photo:
```bash
python -m semantic_image_search --root ~/Pictures index
```

The photo folder is remembered, so later you can leave out `--root`.

Start the web app, then open http://127.0.0.1:8000:
```bash
python -m semantic_image_search serve
```

After deleting photos or adding new photos, you can re-index from the web app with the
**Re-index** button. Alternatively, you can also run:
```bash
python -m semantic_image_search index
```

### Searching

- Type a description. Results update as you type, best match first.
- Exclude things with a minus: `beach -people`, `mountains -"ski lift"`.
- Click a photo to view it. Then use ← → to move between photos, **S** (or
  *Find similar*) for image-to-image search, and Esc to close.
- Drop or paste an image from anywhere to find photos similar to it.
- **Folders** chooses which top-level folders of the photo folder are searched.
- With an empty search box, photos are shown newest first.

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

The tests use a tiny fake embedder, so they need neither the GPU nor the model.
`scripts/compare_models.py` compares models on a sample of your photos. It reports how
well a text query finds a folder of known positives, and saves contact sheets of the top
results.

Code is formatted with `black`.

Dependencies are managed in the `Pipfile`. After changing them, update the lock file and
export it for pip users:
```bash
pipenv lock
pipenv requirements > requirements.txt
```

Then update the versions in `requirements-amd.txt` to match. It is the same list, minus
`torch`, `triton` and the `cuda-*` and `nvidia-*` packages, plus the ROCm build of PyTorch.

## License

[MIT](LICENSE). The SigLIP 2 model is not part of this repo; Google publishes it
under the Apache 2.0 license.
