# Données de démo — provisoire

`kaggle_demo.parquet` est un échantillon **provisoire**, généré pour permettre
de tester le dashboard de bout en bout avant que le Prompt 15 (curation de
l'échantillon de démo définitif) ne soit traité.

Contenu actuel : les 52 fraudes du test set Kaggle CCF
(`data/processed/kaggle/test.parquet`) + un échantillon aléatoire de 1500
transactions normales (`random_state=42`) — soit 1552 lignes, taux de fraude
≈ 3,35 % (volontairement plus élevé que la prévalence réelle de 0,12 % pour
une démo plus parlante ; ce n'est pas un échantillon statistiquement
représentatif).

À remplacer par la version soignée du Prompt 15.
