# Klasyfikacja popularności utworów Spotify — pipeline ML

Projekt zaliczeniowy z zakresu uczenia maszynowego: klasyfikacja binarna określająca, czy utwór osiągnie `popularity >= 60` (klasa pozytywna `1`) na podstawie cech akustycznych oraz atrybutów kategorycznych (`track_genre`, `explicit`).

## Zbiór danych i eksploracja (EDA)
Zbiór `spotify-tracks-dataset.csv` obejmuje 114 000 rekordów i 22 zmienne. Usunięto kolumny identyfikacyjne, metadane tekstowe oraz artefakty indeksowania (`Unnamed: 0.1`, `Unnamed: 0`, `track_id`, `artists`, `album_name`, `track_name`), aby uniknąć szumu i potencjalnego wycieku informacji. W cechach wejściowych nie odnotowano braków danych ani duplikatów całych wierszy (pojedyncze braki występowały wyłącznie w pominiętych polach tekstowych).

## Architektura i implementacja (`projekt.ipynb`)
- Stratyfikowany podział na zbiory treningowy i testowy w proporcji 80/20 (`train_test_split`, `random_state=42`).
- Potok przetwarzania wstępnego (`ColumnTransformer`): standaryzacja zmiennych ciągłych (`StandardScaler`) oraz kodowanie one-hot zmiennych kategorycznych (`OneHotEncoder`, `handle_unknown="ignore"`).
- Porównanie estymatorów: `LogisticRegression` (model bazowy) oraz `RandomForestClassifier` (model zespołowy o ograniczonej głębokości), oba z wagowaniem klas (`class_weight="balanced"`).
- Ewaluacja: metryki `F1-score` oraz `ROC-AUC` na zbiorze testowym, 3-krotna stratyfikowana walidacja krzyżowa (`StratifiedKFold`) dla regresji logistycznej, analiza istotności cech (`feature_importances_`) oraz macierz pomyłek.

## Wyniki eksperymentów
- `LogisticRegression`: F1 = 0.406, ROC-AUC = 0.828 (3-fold CV F1: `[0.412, 0.412, 0.408]`, średnia `0.411`).
- `RandomForestClassifier`: F1 = 0.397, ROC-AUC = 0.810.

W modelu `RandomForestClassifier` najwyższą istotność cech wykazują `instrumentalness` (0.0940), a następnie `liveness` (0.0558), `acousticness` (0.0551), `duration_ms` (0.0539), `loudness` (0.0537), `energy` (0.0536) oraz zmienne gatunkowe `track_genre_pop` (0.0476) i `track_genre_pop-film` (0.0411).

![Macierz pomyłek — RandomForestClassifier](confusion_matrix_rf.png)

## Analiza krytyczna i ograniczenia
Regresja logistyczna osiąga nieznacznie wyższą i bardziej stabilną skuteczność niż las losowy. Rozbieżność pomiędzy wysokim `ROC-AUC` (0.81–0.83) a umiarkowanym `F1-score` (~0.40) wskazuje, że same parametry akustyczne zapewniają pewien sygnał rankingowy, lecz nie wystarczają do precyzyjnej predykcji wysokiej popularności bez uwzględnienia czynników zewnętrznych (promocji, ekspozycji na playlistach, efektu sieciowego oraz popularności wykonawcy).

## Reprodukowalność
1. Instalacja zależności: `pip install -r requirements.txt`
2. Umieszczenie pliku `spotify-tracks-dataset.csv` w katalogu głównym projektu.
3. Wykonanie wszystkich komórek notatnika `projekt.ipynb` (**Run All**).
```[cite: 10]