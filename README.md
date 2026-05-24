# Detectarea emotiilor faciale din imagini

Proiectul implementeaza un sistem de recunoastere a emotiilor faciale folosind deep learning, transfer learning si o interfata Streamlit. Modelul primeste o imagine cu o fata si prezice una dintre cele 7 clase:

- `angry`
- `disgust`
- `fear`
- `happy`
- `neutral`
- `sad`
- `surprise`

Au fost folosite doua seturi de date reale:

- **FER-2013**: imagini grayscale 48x48, dataset clasic pentru facial expression recognition.
- **RAF-DB**: imagini RGB 100x100, fete aliniate si calitate vizuala mai buna.

## Structura proiectului

```text
D3/
  app.py
  fer-2013_bun.ipynb
  raf_db_resnet50.ipynb
  fer2013_multihead.weights.npz
  fer2013_metadata.json
  rafdb_resnet50_multihead.weights.npz
  rafdb_metadata.json
  requirements.txt
  README.md
```

## Notebook-uri

### `fer-2013_bun.ipynb`

Notebook pentru datasetul FER-2013. Include:

- analiza distributiei claselor;
- verificare integritate;
- curatare duplicate intr-o copie separata a datasetului;
- augmentari moderate;
- model ResNet50 cu head-uri personalizate;
- transfer learning;
- fine-tuning gradual;
- evaluare cu accuracy, F1-score, classification report si confusion matrix.

### `raf_db_resnet50.ipynb`

Notebook pentru datasetul RAF-DB. Include:

- maparea claselor numerice la emotii;
- analiza distributiei claselor;
- preprocessing pentru imagini RGB;
- augmentari moderate;
- ResNet50 ca backbone;
- head principal, head auxiliar si head-uri pentru perechi dificile;
- evaluare si salvare weights.

## Model

Backbone-ul final folosit este **ResNet50**, o arhitectura CNN pre-antrenata pe ImageNet.

Strategia de antrenare:

1. **Feature extraction**: backbone-ul ResNet50 este inghetat si se antreneaza doar head-urile noi.
2. **Fine-tuning gradual**: se dezgheata doar ultimele straturi ale backbone-ului, cu learning rate mic.

Nu s-a folosit full fine-tuning ca strategie principala, deoarece dataseturile sunt dezechilibrate si exista risc de overfitting.

## Refinement

A fost testata o etapa de refinement cu hard example mining. Aceasta nu a imbunatatit validation accuracy: train loss scadea si train accuracy crestea, dar validation loss si validation accuracy ramaneau aproape constante.

Din acest motiv, modelul final este cel obtinut dupa fine-tuning, inainte de refinement.

## Ensemble RAF + FER

Aplicatia Streamlit poate combina cele doua modele:

- model antrenat pe RAF-DB;
- model antrenat pe FER-2013.

Logica ensemble:

1. Daca unul dintre modele are incredere peste `90%`, se foloseste acel model.
2. Daca niciun model nu trece pragul, se foloseste media ponderata pe clase:

```text
happy:    0.20 RAF + 0.80 FER
sad:      0.70 RAF + 0.30 FER
fear:     0.30 RAF + 0.70 FER
disgust:  0.70 RAF + 0.30 FER
angry:    0.70 RAF + 0.30 FER
neutral:  0.55 RAF + 0.45 FER
surprise: 0.55 RAF + 0.45 FER
```

## Rulare Streamlit

Activeaza mediul Python in care este instalat TensorFlow:

```powershell
conda activate first
```

### Pornire ensemble RAF + FER

```powershell
set APP_MODEL_VARIANT=ensemble
python -m streamlit run app.py --server.address localhost --server.port 8522
```

Acceseaza:

```text
http://localhost:8522
```

### Pornire doar RAF-DB

```powershell
set APP_MODEL_VARIANT=raf
python -m streamlit run app.py --server.address localhost --server.port 8520
```

Acceseaza:

```text
http://localhost:8520
```

### Pornire doar FER-2013

```powershell
set APP_MODEL_VARIANT=fer
python -m streamlit run app.py --server.address localhost --server.port 8521
```

Acceseaza:

```text
http://localhost:8521
```

## Observatii

- FER-2013 este util ca baseline, dar are rezolutie mica si labeluri zgomotoase.
- RAF-DB are imagini mai calitative si este mai potrivit pentru ResNet50.
- MobileNetV2 a fost testat initial, dar performanta s-a plafonat.
- ResNet50 a oferit rezultate mai bune datorita capacitatii mai mari.
- Ensemble-ul foloseste punctele forte ale ambelor modele.
