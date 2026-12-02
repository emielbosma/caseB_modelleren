## Logboek van Emiel
### Casus B: Image Processing

In dit logboek houd ik bij welke stappen ik bij langs ga en waarom ik bepaalde keuzes maak bij het schrijven van mijn code.

Ik zal bezig gaan met opdracht 3 van Casus B: Soort van YOLO.
Bij het maken van deze opdracht gebruik ik een objectdetectie-algoritme genaamd YOLO (You Only Look Once) om tumoren op afbeeldingen te vinden.

### Uitwerking opdracht 3

**31-11-2026**
Vandaag zoek ik uit wat er precies wordt gevraagd bij opdracht 3 en hoe ik dit het beste kan aanpakken.

Ik werk met 2 datasets. De idc_regular.zip van opdracht 2 en complete_images.zip.

Ook valt me snel op dat deze detectie draait om coördinaten.
In de uitleg wordt deze opdracht verdeeld over 3 stappen:
- Stap 1: Data omzetten naar het YOLO-formaat
- Stap 2: De juiste directory-structuur
- Stap 3: Het model trainen

Ik ga langs elke stap om te kijken of ik alles snap en of ik mogelijk nog meer informatie moet zoeken om aan de slag te gaan.

**2-12-2026**
Vandaag werk ik verder aan opdracht 3 van Casus B.

Ik zal vandaag proberen de eerste code te schrijven, zodat ik een basis heb om mee te werken.

Eerst moet ik ervoor zorgen dat ik bij de te gebruiken data kan komen.

Ik maak meteen een dataset.yaml aan (die bij stap 2 in de uitleg wordt beschreven) en zorg voor een automatische mappenstructuur voor meer overzicht en een goede start.

Dit is nu de dataset.yaml:
```yaml
train: images/train
val: images/val

nc: 1
names: ['tumor']
```

Ik gebruik pathlib om snel en efficient mijn mappenstructuur aan te maken:
```python
from pathlib import Path 

datasets_folder = Path("dataset")

train_images = datasets_folder / "images" / "train"
val_images = datasets_folder / "images" / "val"

train_labels = datasets_folder / "labels" / "train"
val_labels = datasets_folder / "labels" / "val"

train_images.mkdir(parents=True, exist_ok=True)
val_images.mkdir(parents=True, exist_ok=True)

train_labels.mkdir(parents=True, exist_ok=True)
val_labels.mkdir(parents=True, exist_ok=True)
```




