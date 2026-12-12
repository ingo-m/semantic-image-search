# Local semantic image search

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

Code is formatted with `black`.
