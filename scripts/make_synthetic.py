"""Generate synthetic FD001-like files into data/raw (demo only). Run: python -m scripts.make_synthetic"""
from src.config import get_raw_dir
from src.data.synthetic import make_cmapss

if __name__ == "__main__":
    make_cmapss(get_raw_dir())
    print(f"Synthetic data written to {get_raw_dir()}")
