# Google Colab Preparation & Data Transfer Guide

This guide describes how to transfer the verified Stage 3.1 sequence archives and run the Stage 4 PyTorch data-loading verification in **Google Colab** without altering the local Python 3.14.0 macOS environment.

---

## 1. Files Required in Google Colab

Upload the following minimal project artifacts to Google Drive (e.g., `/MyDrive/Stock-Volatility-Forecasting/`), preserving the relative directory structure:

1. **Verified Sequence Archives & Metadata:**
   - `data/sequences/RELIANCE.NS_sequences.npz` & `RELIANCE.NS_metadata.json`
   - `data/sequences/HDFCBANK.NS_sequences.npz` & `HDFCBANK.NS_metadata.json`
   - `data/sequences/INFY.NS_sequences.npz` & `INFY.NS_metadata.json`
   - `data/sequences/ICICIBANK.NS_sequences.npz` & `ICICIBANK.NS_metadata.json`
   - `data/sequences/TCS.NS_sequences.npz` & `TCS.NS_metadata.json`
   - `data/sequences/all_sequences_summary.json`
2. **Core Python Modules:**
   - `src/features.py` (stock ticker list and feature definitions)
   - `src/evaluation.py` (MAE, RMSE, QLIKE metrics)
   - `src/torch_dataset.py` (PyTorch `VolatilitySequenceDataset`, `create_dataloaders`, `set_seed`, `get_device`)
3. **Colab Verification Notebook & Dependencies:**
   - `notebooks/03_colab_data_loading_check.ipynb`
   - `requirements-colab.txt`
4. **Unit Tests (optional, to run PyTorch DataLoader test in Colab):**
   - `tests/test_torch_dataset.py`

*(Total size of `data/sequences/` is ~1.7 MB, making upload to Google Drive or direct Colab upload nearly instantaneous.)*

---

## 2. Colab Runtime Setup

1. Open [Google Colab](https://colab.research.google.com/) and open `notebooks/03_colab_data_loading_check.ipynb`.
2. Select **Runtime $\rightarrow$ Change runtime type $\rightarrow$ T4 GPU** (or CPU for data-loading verification).
3. Google Colab pre-installs compatible versions of `torch`, `numpy`, `pandas`, `scikit-learn`, and `matplotlib` on its native Python runtime (no need to replicate local Python 3.14.0). If needed, verify dependencies with:
   ```python
   !pip install -r /content/drive/MyDrive/Stock-Volatility-Forecasting/requirements-colab.txt
   ```
4. Mount Google Drive and execute all cells in `notebooks/03_colab_data_loading_check.ipynb`.
5. *(Optional)* Run the PyTorch unit test in Colab to confirm full DataLoader and determinism checks pass:
   ```bash
   %cd /content/drive/MyDrive/Stock-Volatility-Forecasting
   !python -m unittest tests/test_torch_dataset.py -v
   ```
