import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import matplotlib.pyplot as plt
import os
from textmining import generate_wordcloud_from_url

# -----------------------------
# 1. Constantes / dictionnaires
# -----------------------------
# 1.1 Traduction des jours de la semaine
weekday_translation = {
    "Monday": "Lundi",
    "Tuesday": "Mardi",
    "Wednesday": "Mercredi",
    "Thursday": "Jeudi",
    "Friday": "Vendredi",
    "Saturday": "Samedi",
    "Sunday": "Dimanche"
}
# 1.2 Établissement d'un ordre entre les jours
weekday_order_fr = ["Lundi", "Mardi", "Mercredi", "Jeudi", "Vendredi", "Samedi", "Dimanche"]

# 1.3 Établissement de tranches horaires
time_ranges = {
    "Matin (6h – 12h)": (6, 12),
    "Après-midi (12h – 18h)": (12, 18),
    "Soir (18h – 24h)": (18, 24),
    "Nuit (0h – 6h)": (0, 6)
}
# 1.4 Traduction des météos
weather_fr = {
    "Clear": "Dégagé", "Overcast": "Couvert", "Cloudy": "Nuageux",
    "Fair": "Beau temps", "Fog": "Brouillard", "Light Rain": "Pluie légère",
    "Mostly Cloudy": "Très nuageux", "Partly Cloudy": "Partiellement nuageux",
    "Rain": "Pluie", "Snow": "Neige", "Thunderstorm": "Orage"
}

# 1.5 Traduction des mois
mois_fr = {
    1: "Janvier", 2: "Février", 3: "Mars", 4: "Avril",
    5: "Mai", 6: "Juin", 7: "Juillet", 8: "Août",
    9: "Septembre", 10: "Octobre", 11: "Novembre", 12: "Décembre"
}
# -----------------------------
# 2. Fonctions utilitaires
# -----------------------------
@st.cache_data
def load_data(raw=False):
    file_name = "Accidents_Cars_Raw.pkl" if raw else "Accidents_Cars.pkl"
    if not os.path.exists(file_name):
        st.error(f"Fichier '{file_name}' non trouvé.")
        return pd.DataFrame()

    df = pd.read_pickle(file_name)
    df['Start_Time'] = pd.to_datetime(df['Start_Time'])

    if not raw:
        df['Date'] = pd.to_datetime(df['Date'])

    return df

# -----------------------------
# 3. Chargement des données
# -----------------------------
## 3.1 Données brutes
df_raw = load_data(raw=True)

## 3.2 Données nettoyées
df_clean = load_data(raw=False)

## 3.3 Comptage des accidents par État
compte_par_etat = df_clean.groupby('State').size()
df_compte_ordonnee = compte_par_etat.reset_index(name='Nombre_d_Accidents').sort_values(by='Nombre_d_Accidents', ascending=False)
df_compte_ordonnee['log_Accidents'] = np.log1p(df_compte_ordonnee['Nombre_d_Accidents'])

# -----------------------------
# 4. Interface Streamlit
# -----------------------------
## 4.1 Sidebar et choix de page
st.sidebar.title("Soutenance Data Management")

page = st.sidebar.selectbox(
    "Choisir une section",
    [
        "Présentation du jeu de données",
        "Statistiques descriptives",
        "Visualisations",
        "Text Mining"
    ]
)
# -----------------------------
# 4.2 Présentation du jeu de données
# -----------------------------
if page == "Présentation du jeu de données":

    st.title("📊 Présentation du jeu de données – US Accidents")

    ## 4.1.1 Source et description
    st.markdown("""
    ### Source et origine des données
    - **Nom du jeu de données** : US Accidents  
    - **Source** : Kaggle – Sobhan Moosavi  
    - **Description** :  
    Ce jeu de données recense les accidents de la route survenus aux États-Unis à partir de
    multiples sources (capteurs de trafic, données météorologiques, rapports d’accidents).
    """)
    ## 4.1.2 Dimension du jeu de données
    st.markdown("### Dimensions du jeu de données")
    st.write(f"**Nombre d’observations :** {df_clean.shape[0]}")
    st.write(f"**Nombre de variables :** {df_clean.shape[1]}")

    ## 4.1.3 Aperçu
    st.markdown("### Aperçu des données")
    st.dataframe(df_clean.head(20), use_container_width=True)

    ## 4.1.4 Description des variables
    st.markdown("### Types et significations des variables")
    descriptions = [
        "Niveau de gravité de l'accident (1 = faible, 4 = très élevé)",   # Severity
        "Date et heure de début de l'accident",                           # Start_Time
        "État américain",                                                 # State
        "Condition météorologique au moment de l'accident",               # Weather_Condition
        "Ville de l'accident",                                            # City
        "Description textuelle de l'accident",                            # Description
        "Année de l'accident",                                            # Year
        "Mois de l'accident",                                             # Month
        "Heure de l'accident",                                            # Hour
        "Jour de la semaine",                                             # Day_of_the_Week
        "Date de l'accident",                                             # Date
        "Gravité sous forme descriptive",                                 # Status_Severity
        "Valeur logarithmique du nombre d’accidents par État"             # log_Accidents
    ]
    variables_description = pd.DataFrame({
        "Variable": df_clean.columns,
        "Type": df_clean.dtypes.astype(str),
        "Description": descriptions
    })

    st.dataframe(variables_description, use_container_width=True)

    ## 4.1.5 Valeurs manquantes avant nettoyage
    st.markdown("### Valeurs manquantes AVANT nettoyage")
    missing_raw = df_raw.isna().sum()
    missing_df_raw = missing_raw[missing_raw > 0].reset_index()
    missing_df_raw.columns = ["Variable", "Nombre de valeurs manquantes"]
    st.dataframe(missing_df_raw, use_container_width=True)

# -----------------------------
# 4.3 Statistiques descriptives
# -----------------------------
elif page == "Statistiques descriptives":

    st.title("📈 Statistiques descriptives")

    st.dataframe(df_compte_ordonnee, use_container_width=True)

    ## 4.3.1 Variables numériques
    st.subheader("Variables numériques")
    st.dataframe(
        df_clean[['Severity']].describe(),
        use_container_width=True
    )
    ## 4.3.2 Variables catégorielles
    st.subheader("Variables catégorielles")
    categorical_col = st.selectbox(
        "Choisir une variable catégorielle",
        ['State', 'City', 'Weather_Condition', 'Status_Severity']
    )

    freq_table = df_clean[categorical_col].value_counts().head(10).reset_index()
    freq_table.columns = [categorical_col, "Fréquence"]

    st.dataframe(freq_table, use_container_width=True)

    ## 4.3.3 Boxplots et outliers (Nombre_d_Accidents et log_Accidents)
    st.subheader("📊 Boxplots et valeurs aberrantes par État")

    # A. Boxplot Nombre_d_Accidents ---
    fig1, ax1 = plt.subplots()
    ax1.boxplot(df_compte_ordonnee['Nombre_d_Accidents'])
    ax1.set_title('Boxplot du nombre d\'accidents par État')
    st.pyplot(fig1)
    # --- Détection outliers sur Nombre_d_Accidents ---
    Q1 = df_compte_ordonnee['Nombre_d_Accidents'].quantile(0.25)
    Q3 = df_compte_ordonnee['Nombre_d_Accidents'].quantile(0.75)
    IQR = Q3 - Q1
    limite_inf = Q1 - 1.5 * IQR
    limite_sup = Q3 + 1.5 * IQR

    outliers = df_compte_ordonnee[(df_compte_ordonnee['Nombre_d_Accidents'] < limite_inf) |
                              (df_compte_ordonnee['Nombre_d_Accidents'] > limite_sup)]

    st.markdown("**Valeurs aberrantes (IQR) :**")
    st.dataframe(outliers, use_container_width=True)

    # B. Boxplot log_Accidents ---
    fig2, ax2 = plt.subplots()
    ax2.boxplot(df_compte_ordonnee['log_Accidents'])
    ax2.set_title('Boxplot log(Accidents) par État')
    st.pyplot(fig2)

    # --- Détection outliers sur log_Accidents ---
    Q1_log = df_compte_ordonnee['log_Accidents'].quantile(0.25)
    Q3_log = df_compte_ordonnee['log_Accidents'].quantile(0.75)
    IQR_log = Q3_log - Q1_log
    limite_inf_log = Q1_log - 1.5 * IQR_log
    limite_sup_log = Q3_log + 1.5 * IQR_log

    outliers_log = df_compte_ordonnee[(df_compte_ordonnee['log_Accidents'] < limite_inf_log) |
                                  (df_compte_ordonnee['log_Accidents'] > limite_sup_log)]

    st.markdown("**Valeurs aberrantes (log-IQR) :**")
    st.dataframe(outliers_log, use_container_width=True)

# -----------------------------
# 4.4 Visualisations
# -----------------------------
elif page == "Visualisations":
    # 4.4.1 KPIs
    st.header("📊 Indicateurs Clés (KPIs)")

    col1, col2 = st.columns(2)
    col1.metric("Total des accidents analysés", f"{len(df_clean):,}")
    col2.metric("État avec le plus d'accidents", df_clean['State'].mode()[0])

    st.subheader("Choix de la métrique d’analyse")

    #Démarches préliminaires
    # Utiliser tout le DataFrame nettoyé
    df_filtered = df_clean.copy()
    # S'assurer que la colonne Date est bien en datetime
    df_filtered['Date'] = pd.to_datetime(df_filtered['Date'])

    ##4.4.2 Vue globale ou logarithmique
    view_choice = st.selectbox(
        "Que souhaitez-vous analyser ?",
        [
        "Vue globale (nombre d'accidents)",
        "Vue logarithmique"
        ]
    )

    if view_choice == "Vue globale (nombre d'accidents)":
        ##A. Carte et graphiques
        st.title("Carte interactive des accidents aux États-Unis")

        #Agrégations nécessaires à la carte
        #Nombre total d'accidents par État
        accidents_count = df_clean.groupby('State').size().reset_index(name='Count')
        fig = px.choropleth(
            accidents_count,
            locations='State',
            locationmode='USA-states',
            color='Count',
            hover_name='State',
            scope='usa',
            color_continuous_scale='Blues',
            labels={'Count':'Nombre d\'accidents'}
        )
        st.plotly_chart(fig)

        # Nombre d'accidents par mois
        accidents_by_month = (
            df_filtered
            .groupby(df_filtered['Date'].dt.month)
            .size()
            .reset_index(name='Count')
        )

        accidents_by_month['Mois'] = accidents_by_month['Date'].map(mois_fr)

        # Ordonner correctement les mois
        ordre_mois = list(mois_fr.values())
        accidents_by_month['Mois'] = pd.Categorical(
            accidents_by_month['Mois'],
            categories=ordre_mois,
            ordered=True
        )

        # Graphique
        st.subheader("Nombre d'accidents par mois")
        fig_month = px.bar(
            accidents_by_month,
            x='Mois',
            y='Count',
            labels={'Count': "Nombre d’accidents", 'Mois': "Mois"},
            title="Nombre d'accidents par mois (toutes années confondues)",
            color='Count',
            color_continuous_scale='Blues'
        )
        st.plotly_chart(fig_month)

        st.subheader("Accidents par tranche horaire et conditions météo")

        # 1. Top 5 conditions météo
        top_weathers = df_filtered['Weather_Condition'].value_counts().head(5).index
        df_top_weather = df_filtered[df_filtered['Weather_Condition'].isin(top_weathers)].copy()

        # 2. Tranches horaires
        df_top_weather['Hour_Bin'] = pd.cut(
            df_top_weather['Hour'],
            bins=[0, 6, 12, 18, 24],
            labels=['Nuit', 'Matin', 'Après-midi', 'Soir'],
            include_lowest=True
        )

        df_top_weather['Weather_Condition'] = (
            df_top_weather['Weather_Condition']
            .map(weather_fr)
            .fillna(df_top_weather['Weather_Condition'])
        )

        # 4. Comptage
        accidents_hour_weather = (
            df_top_weather
            .groupby(['Hour_Bin', 'Weather_Condition'])
            .size()
            .reset_index(name='Count')
        )

        # 5. Graphique
        fig = px.line(
            accidents_hour_weather,
            x='Hour_Bin',
            y='Count',
            color='Weather_Condition',
            markers=True,
            labels={
                'Hour_Bin': 'Tranche horaire',
                'Count': 'Nombre d’accidents',
                'Weather_Condition': 'Météo'
            },
            title="Nombre d'accidents par tranche horaire et condition météo"
        )
        st.plotly_chart(fig)

        df_top_weather['Weekday'] = df_top_weather['Start_Time'].dt.day_name().map(weekday_translation)

        # Ordre des jours
        df_top_weather['Weekday'] = pd.Categorical(df_top_weather['Weekday'], categories=weekday_order_fr, ordered=True)

        st.subheader(f"Moyenne des accidents selon la tranche horaire et le jour")
        selected_label = st.selectbox(
            "Sélectionner une tranche horaire",
            list(time_ranges.keys())
        )

        h_min, h_max = time_ranges[selected_label]

        # --- Filtrage selon la tranche choisie ---
        df_slot = df_top_weather[(df_top_weather['Hour'] >= h_min) & (df_top_weather['Hour'] < h_max)].copy()

        # --- Ajouter la date pour faire une vraie moyenne journalière ---
        df_slot['Date'] = df_slot['Start_Time'].dt.date

        # --- Étape 1 : nombre d’accidents par jour, heure et jour de semaine ---
        daily_counts = df_slot.groupby(['Date', 'Hour', 'Weekday']).size().reset_index(name='Count')

        # --- Étape 2 : calcul de la moyenne par heure et jour de semaine ---
        accidents_hour_day = daily_counts.groupby(['Hour', 'Weekday'])['Count'].mean().reset_index(name='Avg_Count')

        # --- Étape 3 : pivot pour heatmap ---
        accidents_pivot = accidents_hour_day.pivot(
            index='Hour',
            columns='Weekday',
            values='Avg_Count'
        ).fillna(0)

        # --- Heatmap ---
        fig = px.imshow(
            accidents_pivot,
            labels=dict(x="Jour de la semaine", y="Heure", color="Moyenne d'accidents"),
            x=accidents_pivot.columns,
            y=accidents_pivot.index,
            title=f"Moyenne des accidents pour {selected_label} selon le jour de la semaine"
        )
        st.plotly_chart(fig)

    elif view_choice == "Vue logarithmique":

        st.subheader("Analyse Logarithmique (Magnitude)")
        ##A. Carte logarithmique

        st.title("Carte interactive de la Magnitude Logarítmique par État")

        fig_log_map = px.choropleth(
            df_compte_ordonnee,
            locations='State',
            locationmode='USA-states',
            color='log_Accidents',
            hover_name='State',
            scope='usa',
            color_continuous_scale='Reds',
            labels={'log_Accidents':'Magnitude Log(N+1)'}
        )
        st.plotly_chart(fig_log_map)

# -----------------------------
# 4.5 Text Mining
# -----------------------------
elif page == "Text Mining":
    st.title("Text Mining - WordCloud depuis Wikipedia")
    url = "https://en.wikipedia.org/wiki/Motor_vehicle_fatality_rate_in_U.S._by_year"
    st.write(f"Article utilisé : {url}")

    wc = generate_wordcloud_from_url(url)  # appelle la fonction

    # Affiche le WordCloud dans Streamlit
    fig, ax = plt.subplots(figsize=(12,6))
    ax.imshow(wc, interpolation='bilinear')
    ax.axis('off')
    st.pyplot(fig)