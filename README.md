# JalanAman

Bahasa Indonesia: [README.id.md](README.id.md)

A road safety project: four machine learning models built from crash records and photos of road obstacles, packaged in one Streamlit app.

## About

JalanAman is a practice project by Mufid. Its structure follows the take home final exam for the Machine Learning course (AIC01) at Universitas Bunda Mulia: choosing a dataset, classification, clustering, association rules, a CNN, and a demo app. All of the analysis lives in one notebook, [jalanaman.ipynb](jalanaman.ipynb), organized by exam question (Soal 1 to 8). Its sister project is [JalanKu](https://github.com/MufidJK/jalanku).

The app UI and the explanations in the notebook are in Indonesian. Class and segment names below are kept as they appear in the app, with a translation where needed.

## What it does

- **Classification:** predicts whether a crash is Berat (severe) or Ringan (minor) from road conditions and time (RBF SVM vs MLP).
- **Clustering:** groups the vehicles involved in crashes by driver age, vehicle age, and engine size (K-Means vs Agglomerative Ward).
- **Association rules:** finds combinations of conditions that often appear together in crashes (FP-Growth, cross checked with Apriori).
- **CNN:** recognizes 6 types of road obstacles from photos (CNN vs SVM vs MLP).
- **Streamlit app:** three tabs that use all four models: risk prediction and driver segment, factor combinations, and obstacle recognition.

## Screenshots

The "Prediksi risiko & segmen" (risk prediction and segment) tab after filling in the form (rural area, 60 mph, weekend night, 125 cc motorcycle):

![Risk prediction and segment tab](docs/screenshots/tab1.png)

The "Kombinasi faktor" (factor combinations) tab with Area: Desa (rural) and Cahaya: Gelap tanpa lampu (dark, no street lights) selected:

![Factor combinations tab](docs/screenshots/tab2.png)

The "Kenali rintangan" (recognize obstacle) tab after uploading a photo of a car:

![Recognize obstacle tab](docs/screenshots/tab3.png)

## Key results

All numbers come from the output of [jalanaman.ipynb](jalanaman.ipynb) (seed 5).

| Part | Result |
|---|---|
| Classification | RBF SVM was chosen: F1 for the Berat class 0.3875 and Berat recall 0.5734 on 2,000 test rows. |
| Target leakage | With leaky columns included (for example the DfT adjusted severity), Berat F1 is 0.9970. Without them, F1 drops to 0.3897. The 0.997 score is not real. |
| Clustering | K = 4. The "Pengemudi senior" (senior drivers) segment has the highest share of Berat crashes, 27.45%, against an average of 25.23%. |
| Association rules | 8,197 rules (min_support 0.01, confidence ≥ 0.2). The strongest rule leading to Berat: `Batas: 60 mph + Hari: Akhir pekan → Keparahan: Berat` (speed limit 60 mph + weekend → severe), lift 1.61 (1,435 crashes). |
| CNN | Test accuracy 0.8696 (SVM 0.7948, MLP 0.6590). When images are shifted by 2 px, the CNN only drops to 0.8641, while the SVM drops to 0.7554 and the MLP to 0.6141. |

## Data and licenses

- **STATS19 2024** (Collisions and Vehicles), Department for Transport, UK Government: [Road Safety Data](https://www.gov.uk/government/statistical-data-sets/road-safety-open-data). Contains public sector information licensed under the Open Government Licence v3.0. The license text is at [nationalarchives.gov.uk](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/). The notebook downloads these files to `data/` automatically.
- **ROD-Dataset** (Abtin Zandi et al., [Kaggle](https://www.kaggle.com/datasets/abtinzandi/obstacle-detection-dataset)), MIT license. Some of its images come from Roboflow Universe under their own licenses (listed in `citations.txt` inside the dataset).
- The crop file `data/rod_crops_64.npz` is not in the repo. The notebook rebuilds it from ROD (the download steps are in Soal 5).

The MIT license in [LICENSE](LICENSE) covers only the code in this repo. The datasets keep their own licenses.

## How to run

You need Python 3.12. All commands are run in PowerShell (Windows) from the repo root.

**Notebook** (uses `requirements.txt` in the repo root):

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
jupyter lab jalanaman.ipynb
```

**App** (uses `app/requirements.txt`; the models are already in `app/models/`):

```powershell
python -m venv venv-app
.\venv-app\Scripts\Activate.ps1
pip install -r app/requirements.txt
streamlit run app/app.py
```

The browser opens at `http://localhost:8501`. If PowerShell refuses to run `Activate.ps1`, run `Set-ExecutionPolicy -Scope Process Bypass` first. App details and its quick tests are in [app/README.md](app/README.md) (in Indonesian).

## Folder structure

```
jalanaman.ipynb      main notebook (Soal 1-8)
app/                 Streamlit app
  app.py             user interface
  inti.py            loads the models and makes predictions
  models/            saved models (SVM, K-Means, rules, CNN)
  tests/             quick tests that run without a browser
  requirements.txt   packages for the app
docs/screenshots/    app screenshots
data/                datasets (not in the repo)
requirements.txt     packages for rerunning the notebook
LICENSE              MIT license for the code
```

## Limitations

- Severity prediction is still weak. Berat precision is only 0.29, so about 7 out of 10 Berat warnings are wrong. The factors that matter most, such as actual speed or seat belt use, are not in the data. The model is only suitable for a first screening.
- The data is from the UK in 2024 and only covers crashes with casualties that were reported to the police. The results may not hold in Indonesia.
- The difference in Berat share between clusters is small (23.45% to 27.45%), and the association rules only describe conditions among crashes, not the chance that a crash happens.
- The CNN only knows 6 classes and has no "other" class, so a truck or a bus will be forced into one of them. The model also still overfits (train accuracy 0.9857, validation 0.8667).

## AI use

Most of the code and draft text in this repo was written by Claude Code (Anthropic) from Mufid's prompts. Mufid chose the theme and datasets, picked the final models and key parameters (for example SVM, K = 4, min_support 0.01, a CNN with dropout), and reviewed each step before moving on. A breakdown per section is in Soal 8 of the notebook.

## License

The code is released under the MIT license, see [LICENSE](LICENSE). The datasets keep their own licenses, as described in [Data and licenses](#data-and-licenses).
