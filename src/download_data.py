"""
Download and verify the three thesis datasets.

    python -m src.download_data            # from the repository root

Datasets
--------
1. MNIST          (LeCun, Cortes & Burges)        -> datasets/mnist/*.gz
2. Fashion-MNIST  (Xiao, Rasul & Vollgraf, 2017)  -> datasets/fashion_mnist/*.gz
3. Superconductivity (Hamidieh, 2018, UCI id 464) -> datasets/superconductivity/{train,unique_m}.csv

Every file is checked after download:
* MNIST / Fashion-MNIST: MD5 checksum of each .gz file must equal the
  officially published checksum (so a mirror copy is byte-identical to the original).
* Superconductivity: the UCI zip is tried first. If UCI is unreachable a GitHub
  mirror is used, and the *numerical content* is hashed (independent of
  line endings / quoting) and compared with the hash of the original data.
"""
import gzip
import hashlib
import io
import os
import sys
import urllib.request
import zipfile

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "datasets")

IDX_FILES = ["train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz",
             "t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz"]

# Official MD5 checksums (MNIST: as published in torchvision; Fashion-MNIST: official README)
MNIST_MD5 = {
    "train-images-idx3-ubyte.gz": "f68b3c2dcbeaaa9fbdd348bbdeb94873",
    "train-labels-idx1-ubyte.gz": "d53e105ee54ea40749a09fcbcd1e9432",
    "t10k-images-idx3-ubyte.gz": "9fb629c4189551a2d022fa330f9573f3",
    "t10k-labels-idx1-ubyte.gz": "ec29112dd5afa0611ce80d1b7f02629c",
}
FASHION_MD5 = {
    "train-images-idx3-ubyte.gz": "8d4fb7e6c68d591d4c3dfef9ec88bf0d",
    "train-labels-idx1-ubyte.gz": "25c81989df183df01b3e8a0aad5dffbe",
    "t10k-images-idx3-ubyte.gz": "bef4ecab320f06d8554ea6380940ec79",
    "t10k-labels-idx1-ubyte.gz": "bb300cfdad3c16e7a12a480ee83cd310",
}
MNIST_URLS = [
    "https://ossci-datasets.s3.amazonaws.com/mnist/",          # PyTorch's official mirror
    "https://raw.githubusercontent.com/fgnt/mnist/master/",     # GitHub mirror (verified by MD5)
]
FASHION_URLS = [
    "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/",
    "http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/",
]
SC_UCI_ZIP = "https://archive.ics.uci.edu/static/public/464/superconductivty+data.zip"
SC_MIRRORS = [
    "https://raw.githubusercontent.com/adam-binks/machine-learning-superconductors/master/",
    "https://raw.githubusercontent.com/iamramchandra/superconductivity-temperature-prediction/main/",
]
# SHA-256 of the numerical content (rounded to 6 d.p.) of the original files
SC_TRAIN_CONTENT_SHA = "9023fc8aa27cc6a2674002f2e7c3ad61ad8cd3055a5f44208d69d3dd62a1c5b8"
SC_UNIQUE_CONTENT_SHA = "41bc82d309b68d38c34125b6187dcae57a1f4c31cff194658bc0f6be13fbbef7"


def _get(url, timeout=120):
    req = urllib.request.Request(url, headers={"User-Agent": "thesis-downloader"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def md5(data):
    return hashlib.md5(data).hexdigest()


def download_idx(name, folder, urls, checksums):
    out_dir = os.path.join(DATA_DIR, folder)
    os.makedirs(out_dir, exist_ok=True)
    for fname in IDX_FILES:
        path = os.path.join(out_dir, fname)
        if os.path.exists(path) and md5(open(path, "rb").read()) == checksums[fname]:
            print(f"[{name}] {fname}: already present, MD5 OK")
            continue
        for base in urls:
            try:
                data = _get(base + fname)
            except Exception as e:  # network error -> try next mirror
                print(f"[{name}] {base}{fname} failed: {e}")
                continue
            if md5(data) != checksums[fname]:
                print(f"[{name}] {base}{fname}: MD5 mismatch, rejected")
                continue
            open(path, "wb").write(data)
            print(f"[{name}] {fname}: downloaded from {base}, MD5 OK")
            break
        else:
            sys.exit(f"Could not obtain a verified copy of {name}/{fname}")


def sc_train_hash(df):
    return hashlib.sha256(np.round(df.values.astype("float64"), 6).tobytes()).hexdigest()


def sc_unique_hash(df):
    num = np.round(df.drop(columns="material").values.astype("float64"), 6).tobytes()
    return hashlib.sha256(num + "|".join(df.material).encode()).hexdigest()


def verify_sc(train, unique):
    ok = (train.shape == (21263, 82) and unique.shape == (21263, 88)
          and train.columns[-1] == "critical_temp"
          and sc_train_hash(train) == SC_TRAIN_CONTENT_SHA
          and sc_unique_hash(unique) == SC_UNIQUE_CONTENT_SHA)
    return ok


def download_superconductivity():
    out_dir = os.path.join(DATA_DIR, "superconductivity")
    os.makedirs(out_dir, exist_ok=True)
    tp, up = os.path.join(out_dir, "train.csv"), os.path.join(out_dir, "unique_m.csv")
    if os.path.exists(tp) and os.path.exists(up) and verify_sc(pd.read_csv(tp), pd.read_csv(up)):
        print("[Superconductivity] already present, content hash OK")
        return
    sources = []
    try:  # 1) official UCI archive
        z = zipfile.ZipFile(io.BytesIO(_get(SC_UCI_ZIP)))
        sources.append(("UCI", z.read("train.csv"), z.read("unique_m.csv")))
    except Exception as e:
        print(f"[Superconductivity] UCI download failed ({e}); trying mirrors")
    for base in SC_MIRRORS:  # 2) GitHub mirrors
        try:
            sources.append((base, _get(base + "train.csv"), _get(base + "unique_m.csv")))
        except Exception as e:
            print(f"[Superconductivity] mirror {base} failed: {e}")
    for src, tbytes, ubytes in sources:
        train = pd.read_csv(io.BytesIO(tbytes))
        unique = pd.read_csv(io.BytesIO(ubytes))
        if verify_sc(train, unique):
            open(tp, "wb").write(tbytes)
            open(up, "wb").write(ubytes)
            print(f"[Superconductivity] saved from {src}; shape/content hash OK")
            return
        print(f"[Superconductivity] {src}: content verification failed, rejected")
    sys.exit("Could not obtain a verified copy of the Superconductivity data")


def load_idx(path):
    """Read an IDX file (the original MNIST binary format)."""
    with gzip.open(path, "rb") as f:
        data = f.read()
    magic = int.from_bytes(data[0:4], "big")
    ndim = magic & 0xFF
    dims = [int.from_bytes(data[4 + 4 * i: 8 + 4 * i], "big") for i in range(ndim)]
    return np.frombuffer(data, dtype=np.uint8, offset=4 + 4 * ndim).reshape(dims)


def main():
    download_idx("MNIST", "mnist", MNIST_URLS, MNIST_MD5)
    download_idx("Fashion-MNIST", "fashion_mnist", FASHION_URLS, FASHION_MD5)
    download_superconductivity()
    print("All datasets downloaded and verified.")


if __name__ == "__main__":
    main()
