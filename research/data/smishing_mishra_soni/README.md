# SMS Phishing Dataset for Machine Learning and Pattern Recognition

- Authors: Sandhya Mishra, Devpriya Soni (Mendeley Data, v1, 2022-06-20)
- DOI: 10.17632/f45bkkt8pr.1 · https://data.mendeley.com/datasets/f45bkkt8pr/1
- **License: CC BY 4.0** (per the dataset page, checked 2026-11-08). Attribution required; cite the
  dataset and the authors' paper "SMS Phishing Dataset for Machine Learning and Pattern Recognition".
- Downloaded 2026-11-08: `raw/Dataset_5971.zip` (244,698 bytes, sha256
  `9bbf3188fdad81495d8e82825648b9b63b53fc86841a3d26c02629990b233cc3`, matches Mendeley's listing),
  unzipped to `raw/Dataset_5971.csv`.
- Contents: 5,971 messages: 4,844 ham, 638 smishing, 489 spam. Columns LABEL, TEXT, URL, EMAIL, PHONE.

## Known issues (seen on inspection)

- Label case is inconsistent (`Smishing`/`smishing`, `spam`/`Spam`); normalised by `research/make_real_dataset.py`.
- 22 duplicate texts; removed.
- Some messages contain corrupted characters (lost currency symbols etc.).
- The authors thank the creators of the UCI SMS Spam Collection; the ham text reads like that older,
  conversational SMS. Smishing and ham therefore differ in style and era, which makes the task easier
  than real-world triage and can be exploited by a model through style alone. Treat accuracy here as an
  upper bound.
- `spam` (mostly promotions) is dropped, not mapped to either class.

Converted experiment file: `../smishing_v0.jsonl` (`python research/make_real_dataset.py`).
