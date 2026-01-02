import pandas as pd
import numpy as np

# 1. Définition du chemin d'accès au fichier
file_path = r'D:\Projet Data Managment\US_Accidents_March23.csv'


def get_clean_data(file_path, return_raw=False):
    """
    Charge, nettoie et prépare le DataFrame des accidents.
    Si return_raw=True, renvoie le DataFrame brut avant nettoyage.
    """
    colonnes_necessaires = [
        'Severity',
        'Start_Time',
        'State',
        'Weather_Condition',
        'City',
        'Description'
    ]

    # Charger le CSV dans df_raw
    df_raw = pd.read_csv(
        file_path,
        usecols=colonnes_necessaires,
        low_memory=False,
        nrows=500000
    )

    # Si on veut le DataFrame brut
    if return_raw:
        return df_raw

    # Sinon, on continue avec le nettoyage
    df = df_raw.copy()

    # --- Diagnostic après nettoyage ---
    print("Valeurs manquantes par colonne :")
    print(df.isna().sum())
    print("Nombre de lignes dupliquées :", df.duplicated().sum())

    # Nettoyage et feature engineering
    city_mode_by_state = df.groupby('State')['City'].agg(lambda x: x.mode()[0] if not x.mode().empty else None)
    df['City'] = df['City'].fillna(df['State'].map(city_mode_by_state))

    df = df.dropna(subset=['Description']).drop_duplicates()
    df['Start_Time'] = pd.to_datetime(df['Start_Time'], errors='coerce')
    df['Year'] = df['Start_Time'].dt.year
    df['Month'] = df['Start_Time'].dt.month
    df['Hour'] = df['Start_Time'].dt.hour
    df['Day_of_Week'] = df['Start_Time'].dt.day_name(locale='en_US')
    df['Date'] = df['Start_Time'].dt.date

    weather_mode_by_state = df.groupby(['State', 'Month'])['Weather_Condition'].agg(lambda x: x.mode()[0] if not x.mode().empty else None)
    df['group'] = list(zip(df['State'], df['Month']))
    df['Weather_Condition'] = df['Weather_Condition'].fillna(df['group'].map(weather_mode_by_state))
    df = df.drop(columns='group')

    severity_map = {1: "Peu grave", 2: "Légèrement grave", 3: "Grave", 4: "Très grave"}
    df['Status_Severity'] = df['Severity'].map(severity_map)

    compte_par_etat = df.groupby('State').size()
    df_compte_ordonnee = compte_par_etat.reset_index(name='Nombre_d_Accidents').sort_values(by='Nombre_d_Accidents', ascending=False)
    df_compte_ordonnee['log_Accidents'] = np.log1p(df_compte_ordonnee['Nombre_d_Accidents'])
    df = df.merge(df_compte_ordonnee[['State', 'log_Accidents']], on='State', how='left')

    return df, df_compte_ordonnee

# --- Exécution du script ---
if __name__ == '__main__':
    print("Démarrage du nettoyage des données...")

    # DataFrame brut
    df_raw = get_clean_data(file_path, return_raw=True)
    df_raw.to_pickle("Accidents_Cars_Raw.pkl")
    print(f"PKL brut sauvegardé : {len(df_raw)} lignes.")

    # DataFrame nettoyé
    df_final, _ = get_clean_data(file_path, return_raw=False)

    # Maintenant df_final est un DataFrame et .to_pickle fonctionnera
    df_final.to_pickle("Accidents_Cars.pkl")
    print(f"PKL nettoyé sauvegardé : {len(df_final)} lignes.")

    print("Nettoyage terminé.")