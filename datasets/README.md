# Datasets

The raw data are **not committed**. Download and verify them with:

```bash
python -m src.download_data
```

| Folder | Source | Verification | Licence |
|---|---|---|---|
| `mnist/` | LeCun, Cortes & Burges; official MNIST IDX files (mirror used if the primary host is unreachable) | MD5 of every `.gz` must equal the published checksum | CC BY-SA 3.0 |
| `fashion_mnist/` | https://github.com/zalandoresearch/fashion-mnist | MD5 = checksums in the official README | MIT |
| `superconductivity/` | https://archive.ics.uci.edu/dataset/464/superconductivty+data (GitHub mirror as fallback) | shape 21263×82 / 21263×88 and SHA-256 of the numeric content | CC BY 4.0 |

Notes recorded during this project (December 2026): the Keras/Google Cloud MNIST bucket and the UCI archive were
unreachable from the execution sandbox, so byte-identical MNIST files were obtained from a GitHub mirror (MD5 verified)
and the Superconductivity CSVs from two independent GitHub mirrors whose numerical content was identical
(content hash stored in `src/download_data.py`). On a normal internet connection the script tries the official hosts first.
