# Obesity Classification Web App - Opsi 2

Project ini memakai pipeline yang disamakan dengan notebook model per orang:
- Manual mapping untuk fitur kategori
- `train_test_split(test_size=0.3, random_state=42)` tanpa stratify
- Target `Obesity` tetap berupa label teks/string
- 4 model: KNN, SVM, Decision Tree, Neural Network

## Jalankan web

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Training ulang full GridSearchCV

```bash
python train_obesity_models.py
```

## Training cepat memakai best parameter dari notebook model asli

```bash
python train_obesity_models_fast.py
```
