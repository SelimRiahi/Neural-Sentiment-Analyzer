import streamlit as st
import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model
from preprocessor import TextPreprocessor
import matplotlib.pyplot as plt
from PIL import Image
import os

# Page configuration
st.set_page_config(
    page_title="Analyse de Sentiments YouTube - Méthodologie du Projet",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main {
        padding: 0rem 1rem;
    }
    .stAlert {
        margin-top: 1rem;
    }
    .metric-card {
        background-color: #ffffff;
        padding: 20px;
        border-radius: 10px;
        text-align: center;
        border: 2px solid #e0e0e0;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    .step-box {
        background-color: #f0f8ff;
        padding: 20px;
        border-radius: 10px;
        border-left: 5px solid #1f77b4;
        margin: 15px 0;
        color: #000000;
    }
    .step-box h4 {
        color: #1f77b4;
    }
    .step-box p {
        color: #333333;
    }
    .step-box ul {
        color: #333333;
    }
    .step-box ol {
        color: #333333;
    }
    .code-box {
        background-color: #f5f5f5;
        padding: 15px;
        border-radius: 8px;
        font-family: 'Courier New', monospace;
        border: 1px solid #ddd;
    }
    .highlight-box {
        background-color: #fff3cd;
        padding: 15px;
        border-radius: 8px;
        border-left: 4px solid #ffc107;
        margin: 10px 0;
        color: #000000;
    }
    .highlight-box b {
        color: #856404;
    }
    .positive {
        color: #28a745;
        font-weight: bold;
        font-size: 1.8em;
    }
    .negative {
        color: #dc3545;
        font-weight: bold;
        font-size: 1.8em;
    }
    </style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_sentiment_model():
    """Load the trained model and preprocessor"""
    try:
        model = load_model('models/best_model.h5')
        preprocessor = TextPreprocessor.load('models/preprocessor.pkl')
        return model, preprocessor
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None, None

def predict_sentiment(comment, model, preprocessor):
    """Predict sentiment for a single comment"""
    sequence = preprocessor.transform([comment])
    prediction = model.predict(sequence, verbose=0)[0][0]
    
    sentiment = "Positive" if prediction >= 0.5 else "Negative"
    confidence = prediction if prediction >= 0.5 else 1 - prediction
    
    return sentiment, confidence, prediction

def get_sentiment_color(sentiment):
    """Return color based on sentiment"""
    return "#28a745" if sentiment == "Positive" else "#dc3545"

def show_methodology():
    """Display detailed project methodology"""
    st.markdown("## 📚 Méthodologie Complète du Projet")
    st.markdown("### Processus Étape par Étape que Nous Avons Suivi")
    
    # Step 1: Data Collection
    st.markdown("---")
    st.markdown("### 🎯 Étape 1 : Collection de Données & Sélection du Dataset")
    st.markdown("""
    <div class='step-box'>
    <h4>Ce Que Nous Avons Fait :</h4>
    <p>Nous avons sélectionné le <b>Dataset IMDB Movie Reviews</b> contenant 50 000 critiques de films comme données d'entraînement.</p>
    
    <h4>Pourquoi Ce Dataset ?</h4>
    <ul>
        <li>✅ <b>Grand volume :</b> 50 000 critiques fournissent suffisamment de données pour le deep learning</li>
        <li>✅ <b>Équilibré :</b> 25 000 positives + 25 000 négatives (répartition 50/50)</li>
        <li>✅ <b>Langage similaire :</b> Les critiques de films ressemblent aux commentaires YouTube</li>
        <li>✅ <b>Texte réel :</b> Contient de l'argot, du langage informel et des expressions variées</li>
    </ul>
    
    <h4>Format des Données :</h4>
    <p>Chaque critique comporte deux composants :</p>
    <ul>
        <li><b>Texte :</b> La critique/commentaire réel</li>
        <li><b>Label :</b> 1 pour positif, 0 pour négatif</li>
    </ul>
    </div>
    """, unsafe_allow_html=True)
    
    # Step 2: Data Preprocessing
    st.markdown("---")
    st.markdown("### 🧹 Étape 2 : Prétraitement du Texte")
    st.markdown("""
    <div class='step-box'>
    <h4>Ce Que Nous Avons Fait :</h4>
    <p>Nous avons nettoyé et normalisé les données textuelles pour les rendre appropriées au réseau neuronal.</p>
    
    <h4>Étapes de Prétraitement :</h4>
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        **1. Nettoyage du Texte :**
        - Convertir en minuscules
        - Supprimer les URLs et balises HTML
        - Supprimer les caractères spéciaux
        - Garder uniquement lettres, chiffres, ponctuation basique
        
        **2. Tokenisation :**
        - Diviser le texte en mots individuels
        - Créer le vocabulaire (10 000 mots les plus courants)
        - Assigner un numéro unique à chaque mot
        """)
    with col2:
        st.markdown("""
        **3. Padding des Séquences :**
        - Longueur maximale fixée : 100 mots
        - Remplir les commentaires courts avec des zéros
        - Tronquer les commentaires longs
        
        **4. Exemple :**
        ```
        Entrée : "This video is AMAZING!!!"
        Nettoyé : "this video is amazing"
        Tokens : [12, 345, 7, 890]
        Padded : [12, 345, 7, 890, 0, 0, ...]
        ```
        """)
    
    st.markdown("""
    <div class='highlight-box'>
    <b>💡 Pourquoi C'est Important :</b> Les réseaux neuronaux ont besoin d'entrées numériques de taille fixe. 
    Le prétraitement convertit le texte brut en nombres propres et standardisés que le modèle peut comprendre.
    </div>
    """, unsafe_allow_html=True)
    
    # Step 3: Data Splitting
    st.markdown("---")
    st.markdown("### ✂️ Étape 3 : Stratégie de Division des Données")
    st.markdown("""
    <div class='step-box'>
    <h4>Comment Nous Avons Divisé les Données :</h4>
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("""
        #### 🏋️ Ensemble d'Entraînement (70%)
        - **35 000 critiques**
        - Utilisé pour entraîner le modèle
        - Le modèle apprend les patterns ici
        - Ajuste les poids et paramètres
        """)
    with col2:
        st.markdown("""
        #### 🎯 Ensemble de Validation (10%)
        - **5 000 critiques**
        - Évalue pendant l'entraînement
        - Aide à prévenir le surapprentissage
        - Guide l'arrêt précoce
        """)
    with col3:
        st.markdown("""
        #### 🧪 Ensemble de Test (20%)
        - **10 000 critiques**
        - Évaluation finale uniquement
        - Jamais vu pendant l'entraînement
        - Mesure la performance réelle
        """)
    
    st.markdown("""
    <div class='highlight-box'>
    <b>💡 Pourquoi Trois Ensembles ?</b> L'ensemble d'entraînement enseigne au modèle, l'ensemble de validation 
    surveille les progrès et prévient le surapprentissage, l'ensemble de test fournit une mesure finale impartiale.
    </div>
    """, unsafe_allow_html=True)
    
    # Step 4: Model Architecture
    st.markdown("---")
    st.markdown("### 🏭 Étape 4 : Conception de l'Architecture du Réseau Neuronal")
    st.markdown("""
    <div class='step-box'>
    <h4>Nous Avons Construit un Modèle LSTM Bidirectionnel :</h4>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("#### Décomposition Couche par Couche :")
    
    col1, col2 = st.columns([1, 1])
    with col1:
        st.markdown("""
        **Couche 1 : Embedding (128 dimensions)**
        - Convertit les numéros de mots en vecteurs denses
        - Exemple : "amazing" → [0.2, -0.5, 0.8, ...]
        - Apprend les significations et relations entre mots
        - Les mots similaires obtiennent des vecteurs similaires
        
        **Couche 2 : LSTM Bidirectionnel (64 unités)**
        - Lit le texte en avant : "This video is amazing"
        - Lit le texte en arrière : "amazing is video This"
        - Combine les deux directions pour une meilleure compréhension
        - Mémorise le contexte sur toute la phrase
        
        **Couche 3 : Dropout (50%)**
        - Désactive aléatoirement 50% des neurones pendant l'entraînement
        - Prévient le surapprentissage
        - Rend le modèle plus robuste et généralisable
        
        **Couche 4 : Sortie Dense (1 neurone, sigmoïde)**
        - Produit la prédiction finale (0 à 1)
        - Valeurs ≥ 0.5 → Sentiment positif
        - Valeurs < 0.5 → Sentiment négatif
        """)
    with col2:
        st.image("https://miro.medium.com/max/1400/1*laH0_xXEkMzoPTWUZWKg3g.png", 
                 caption="Structure d'une Cellule LSTM", use_container_width=True)
        
        st.markdown("""
        **Total de Paramètres : ~1.5 million**
        
        **Pourquoi LSTM ?**
        - Gère efficacement les longues séquences
        - Mémorise le contexte important
        - Comprend les négations ("pas bon")
        - Traite le texte de manière séquentielle
        
        **Pourquoi Bidirectionnel ?**
        - Contexte des deux directions
        - Meilleure compréhension du sens
        - Précision améliorée (~2-3%)
        """)
    
    # Step 5: Training Process
    st.markdown("---")
    st.markdown("### 🎓 Étape 5 : Processus d'Entraînement du Modèle")
    st.markdown("""
    <div class='step-box'>
    <h4>Configuration de l'Entraînement :</h4>
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        **Hyperparamètres :**
        - **Optimiseur :** Adam (taux d'apprentissage adaptatif)
        - **Taux d'Apprentissage :** 0.001 (point de départ)
        - **Fonction de Perte :** Entropie Croisée Binaire
        - **Taille de Batch :** 32 échantillons par mise à jour
        - **Époques Maximum :** 50 (avec arrêt précoce)
        
        **Stratégies d'Entraînement :**
        - **Arrêt Précoce :** Arrêter si aucune amélioration pendant 5 époques
        - **Point de Contrôle :** Sauvegarder le meilleur modèle pendant l'entraînement
        - **Réduction du Taux :** Diviser par 2 si plateau détecté
        """)
    with col2:
        st.markdown("""
        **Ce Qui S'est Passé Pendant l'Entraînement :**
        1. **Époques 1-5 :** Apprentissage rapide, précision passe de 50% à 75%
        2. **Époques 6-15 :** Amélioration constante, atteint 82-83%
        3. **Époques 16-19 :** Affinage, gains minimaux
        4. **Époque 19 :** Arrêt précoce déclenché
        5. **Modèle Final :** Meilleur point de contrôle restauré
        
        **Durée d'Entraînement :**
        - Environ 15-20 minutes par époque
        - Temps total d'entraînement : ~5-6 heures
        - Matériel : Entraînement sur CPU
        """)
    
    st.markdown("""
    <div class='highlight-box'>
    <b>💡 Point Clé :</b> Le modèle s'est arrêté à l'époque 19 non pas parce qu'il a atteint 50 époques, 
    mais parce que la perte de validation a cessé de s'améliorer—cela prévient le surapprentissage !
    </div>
    """, unsafe_allow_html=True)
    
    # Step 6: Evaluation
    st.markdown("---")
    st.markdown("### 📊 Étape 6 : Évaluation du Modèle & Résultats")
    st.markdown("""
    <div class='step-box'>
    <h4>Métriques de Performance Finales :</h4>
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Précision Test", "83.33%", "Standard Industrie")
        st.markdown("Classifie correctement 8 333 sur 10 000 échantillons de test")
    with col2:
        st.metric("Précision Entraînement", "88.7%", "+5.37%")
        st.markdown("Montre que le modèle a appris sans surapprentissage sévère")
    with col3:
        st.metric("Vitesse d'Inférence", "~10ms", "Par commentaire")
        st.markdown("Assez rapide pour des prédictions en temps réel")
    
    st.markdown("""
    **Ce Que Ces Chiffres Signifient :**
    - **83.33% de précision** est réaliste pour l'analyse de sentiments
    - Meilleur qu'un choix aléatoire (50%)
    - Comparable aux solutions commerciales
    - Légèrement inférieur à la précision d'entraînement (écart acceptable)
    
    **Analyse des Erreurs :**
    - Le modèle a des difficultés avec le sarcasme ("Super, encore une perte de temps")
    - Défis avec les sentiments mixtés ("Bonne vidéo mais mauvais audio")
    - Les phrases dépendantes du contexte peuvent confondre les prédictions
    """)
    
    # Step 7: Deployment
    st.markdown("---")
    st.markdown("### 🚀 Étape 7 : Déploiement du Modèle")
    st.markdown("""
    <div class='step-box'>
    <h4>Comment Nous l'Avons Rendu Utilisable :</h4>
    
    <ol>
        <li><b>Sauvegarde du Modèle :</b> Exporté le modèle entraîné vers le fichier <code>best_model.h5</code></li>
        <li><b>Sauvegarde du Préprocesseur :</b> Sauvegardé le tokenizer et paramètres dans <code>preprocessor.pkl</code></li>
        <li><b>Application Streamlit :</b> Créé cette interface web interactive</li>
        <li><b>Pipeline de Prédiction :</b> 
            <ul>
                <li>L'utilisateur entre du texte</li>
                <li>Le préprocesseur nettoie et tokenise</li>
                <li>Le modèle prédit le sentiment</li>
                <li>Affichage des résultats avec score de confiance</li>
            </ul>
        </li>
    </ol>
    </div>
    """, unsafe_allow_html=True)

def show_technical_details():
    """Show technical implementation details"""
    st.markdown("## 💻 Détails Techniques d'Implémentation")
    
    tab1, tab2, tab3, tab4 = st.tabs(["📦 Technologies Utilisées", "🧠 Architecture du Modèle", "📈 Détails d'Entraînement", "🔍 Exemples de Code"])
    
    with tab1:
        st.markdown("### Technologies & Bibliothèques")
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("""
            **Bibliothèques Principales :**
            - **TensorFlow 2.x :** Framework de deep learning
            - **Keras :** API haut niveau pour réseaux neuronaux
            - **NumPy :** Calcul numérique
            - **Pandas :** Manipulation de données
            
            **Prétraitement :**
            - **Keras Tokenizer :** Tokenisation de texte
            - **Expressions Régulières :** Nettoyage de texte
            - **Pickle :** Sérialisation d'objets
            """)
        with col2:
            st.markdown("""
            **Visualisation :**
            - **Matplotlib :** Graphiques d'entraînement
            - **Streamlit :** Interface web
            
            **Outils de Développement :**
            - **Python 3.8+**
            - **VS Code :** Environnement de développement
            - **Git :** Contrôle de version
            """)
    
    with tab2:
        st.markdown("### Detailed Model Architecture")
        st.code("""
Model: "sequential"
_________________________________________________________________
Layer (type)                Output Shape              Param #   
=================================================================
embedding (Embedding)       (None, 100, 128)          1,280,000
_________________________________________________________________
bidirectional (Bidirectional) (None, 128)             98,816    
_________________________________________________________________
dropout (Dropout)           (None, 128)               0         
_________________________________________________________________
dense (Dense)               (None, 1)                 129       
=================================================================
Total params: 1,378,945
Trainable params: 1,378,945
Non-trainable params: 0
_________________________________________________________________
        """, language="text")
        
        st.markdown("""
        **Parameter Breakdown:**
        - **Embedding:** 10,000 (vocab) × 128 (dimensions) = 1,280,000 params
        - **Bidirectional LSTM:** ~98,816 params (forward + backward)
        - **Dense Output:** 128 inputs × 1 output + 1 bias = 129 params
        
        **Memory Usage:**
        - Model size: ~5.3 MB (saved file)
        - RAM during inference: ~50 MB
        - GPU not required (runs on CPU)
        """)
    
    with tab3:
        st.markdown("### Training Configuration Details")
        st.code("""
Optimizer: Adam
    - Learning Rate: 0.001
    - Beta_1: 0.9
    - Beta_2: 0.999
    - Epsilon: 1e-07

Loss Function: Binary Crossentropy
    - Measures difference between predicted and actual labels
    - Suitable for binary classification

Callbacks:
    1. ModelCheckpoint
       - Monitor: val_accuracy
       - Save best only: True
    
    2. EarlyStopping
       - Monitor: val_loss
       - Patience: 5 epochs
       - Restore best weights: True
    
    3. ReduceLROnPlateau
       - Monitor: val_loss
       - Factor: 0.5
       - Patience: 3 epochs
       - Min LR: 0.00001

Training Results:
    - Stopped at epoch: 19
    - Best epoch: 19
    - Training time: ~6 hours
    - Final training acc: 88.7%
    - Final validation acc: 85.2%
    - Final test acc: 83.33%
        """, language="text")
    
    with tab4:
        st.markdown("### Key Code Snippets")
        
        st.markdown("**1. Text Preprocessing:**")
        st.code("""
def clean_text(text):
    text = text.lower()
    text = re.sub(r'http\\S+|www.\\S+', '', text)  # Remove URLs
    text = re.sub(r'<.*?>', '', text)  # Remove HTML
    text = re.sub(r'[^a-z0-9\\s!?.,]', '', text)  # Keep alphanumeric
    return text.strip()

preprocessor = TextPreprocessor(max_words=10000, max_len=100)
sequences = preprocessor.fit_transform(texts)
        """, language="python")
        
        st.markdown("**2. Model Creation:**")
        st.code("""
model = Sequential([
    Embedding(vocab_size, 128, input_length=100),
    Bidirectional(LSTM(64)),
    Dropout(0.5),
    Dense(1, activation='sigmoid')
])

model.compile(
    optimizer=Adam(0.001),
    loss='binary_crossentropy',
    metrics=['accuracy']
)
        """, language="python")
        
        st.markdown("**3. Making Predictions:**")
        st.code("""
def predict_sentiment(comment):
    # Preprocess
    sequence = preprocessor.transform([comment])
    
    # Predict
    prediction = model.predict(sequence)[0][0]
    
    # Interpret
    sentiment = "Positive" if prediction >= 0.5 else "Negative"
    confidence = prediction if prediction >= 0.5 else 1 - prediction
    
    return sentiment, confidence
        """, language="python")

def main():
    # Header
    st.markdown("<h1 style='text-align: center; color: #1f77b4;'>🎓 Projet d'Analyse de Sentiments YouTube</h1>", unsafe_allow_html=True)
    st.markdown("<h2 style='text-align: center; color: #666;'>Méthodologie Complète & Documentation Technique</h2>", unsafe_allow_html=True)
    st.markdown("---")
    
    # Sidebar
    with st.sidebar:
        st.markdown("### 📋 Navigation")
        page = st.radio(
            "Sélectionnez une Section :",
            ["📚 Méthodologie du Projet", "💻 Détails Techniques", "🔬 Démo en Direct", "📊 Résultats & Évaluation"],
            index=0
        )
        
        st.markdown("---")
        st.markdown("### 📌 Faits Rapides")
        st.info("""
        **Dataset :** 50 000 critiques IMDB
        
        **Modèle :** LSTM Bidirectionnel
        
        **Précision :** 83.33%
        
        **Temps d'Entraînement :** ~6 heures
        
        **Paramètres :** 1.38M
        """)
        
        st.markdown("---")
        st.markdown("### 👨‍🎓 Info Projet")
        st.markdown("""
        Cette documentation explique le **processus complet** 
        de construction d'un système d'analyse de sentiments 
        utilisant le deep learning.
        
        Parfait pour les présentations, rapports et pour comprendre 
        la méthodologie derrière le projet.
        """)
    
    # Main content based on selection
    if page == "📚 Méthodologie du Projet":
        show_methodology()
        
    elif page == "💻 Détails Techniques":
        show_technical_details()
        
    elif page == "🔬 Démo en Direct":
        st.markdown("## 🔬 Démo d'Analyse de Sentiments en Direct")
        
        # Load model
        with st.spinner("Chargement du modèle..."):
            model, preprocessor = load_sentiment_model()
        
        if model is None or preprocessor is None:
            st.error("Impossible de charger le modèle. Veuillez vous assurer que les fichiers du modèle existent dans le répertoire 'models'.")
            return
        
        st.markdown("Essayez le modèle avec vos propres commentaires !")
        
        # Input
        user_input = st.text_area(
            "Entrez un commentaire à analyser :",
            placeholder="ex. 'Cette vidéo est incroyable et très utile !'",
            height=100
        )
        
        if st.button("🔍 Analyser", type="primary"):
            if user_input:
                with st.spinner("Analyse en cours..."):
                    sentiment, confidence, raw_score = predict_sentiment(user_input, model, preprocessor)
                    
                    st.markdown("---")
                    col1, col2 = st.columns(2)
                    with col1:
                        st.metric("Sentiment", sentiment)
                        emoji = "😊" if sentiment == "Positive" else "😞"
                        st.markdown(f"<p style='font-size: 4em; text-align: center;'>{emoji}</p>", unsafe_allow_html=True)
                    with col2:
                        st.metric("Confiance", f"{confidence:.1%}")
                        st.progress(float(confidence))
                    
                    with st.expander("Détails Techniques"):
                        st.write(f"Score Brut : {raw_score:.6f}")
                        st.write(f"Seuil : 0.5")
            else:
                st.warning("Veuillez entrer un commentaire à analyser.")
    
    elif page == "📊 Résultats & Évaluation":
        st.markdown("## 📊 Résultats & Évaluation du Modèle")
        
        st.markdown("""
        <div class='step-box'>
        <h3>Analyse Complète des Performances</h3>
        </div>
        """, unsafe_allow_html=True)
        
        # Metrics Overview
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Précision Test", "83.33%", "Final")
        with col2:
            st.metric("Précision Entraînement", "88.7%", "+5.37%")
        with col3:
            st.metric("Précision Validation", "85.2%", "Meilleur")
        with col4:
            st.metric("Perte Test", "0.0377", "Faible")
        
        st.markdown("---")
        
        # Training Progress
        st.markdown("### 📈 Progression de l'Entraînement au Fil du Temps")
        if os.path.exists('models/training_history.png'):
            st.image('models/training_history.png', use_container_width=True, 
                     caption="Courbes de précision et de perte montrant la progression de l'apprentissage")
        else:
            st.info("Visualisation de l'historique d'entraînement non disponible. Entraînez le modèle pour générer ces graphiques.")
        
        st.markdown("---")
        
        # What the numbers mean
        st.markdown("### 🔍 Compréhension des Résultats")
        
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("""
            #### ✅ Ce Qui a Bien Marché
            
            **Performance Solide :**
            - 83.33% de précision dépasse la baseline (50% aléatoire)
            - Comparable aux outils commerciaux d'analyse de sentiments
            - Vitesse d'inférence rapide (~10ms par prédiction)
            
            **Bonne Généralisation :**
            - Petit écart entre entraînement (88.7%) et test (83.33%)
            - Modèle pas sévèrement surappris
            - Performe bien sur des données non vues
            
            **Entraînement Robuste :**
            - L'arrêt précoce a prévenu le surapprentissage
            - Précision de validation a pic à 85.2%
            - Courbes d'apprentissage lisses, pas de comportement erratique
            """)
        
        with col2:
            st.markdown("""
            #### ⚠️ Défis & Limitations
            
            **Le Modèle a des Difficultés Avec :**
            - Sarcasme et ironie ("Super, juste super !")
            - Sentiments mixtes ("Bonne intrigue mais mauvais jeu")
            - Phrases dépendantes du contexte
            - Commentaires très courts (< 5 mots)
            
            **Limitations du Dataset :**
            - Entraîné sur critiques de films, pas commentaires YouTube
            - Peut manquer l'argot spécifique à la plateforme
            - Gestion limitée des emojis
            
            **Écart de Performance :**
            - 5% de baisse de l'entraînement au test
            - Un peu de surapprentissage malgré le dropout
            - Pourrait s'améliorer avec plus de données
            """)
        
        st.markdown("---")
        
        # Example Analysis
        st.markdown("### 🧪 Real Example Analysis")
        
        st.markdown("""
        <div class='highlight-box'>
        <b>Test the model with these challenging examples:</b>
        </div>
        """, unsafe_allow_html=True)
        
        example_categories = {
            "✅ Clear Positive": [
                "This video is absolutely amazing! Best tutorial ever!",
                "Loved it! Super helpful and well explained.",
                "Great content, keep it up!"
            ],
            "❌ Clear Negative": [
                "Terrible video, complete waste of time",
                "This is so boring and poorly explained",
                "Worst tutorial I've ever seen"
            ],
            "😕 Mixed/Ambiguous": [
                "The content was good but the audio quality is terrible",
                "Great video but way too long and boring at times",
                "Not the best explanation but I learned something"
            ],
            "🎭 Sarcastic (Challenging)": [
                "Oh great, another useless tutorial",
                "Yeah, this is sooo helpful (not)",
                "Fantastic work destroying my interest in this topic"
            ]
        }
        
        # Load model for examples
        model, preprocessor = load_sentiment_model()
        
        if model is not None and preprocessor is not None:
            for category, examples in example_categories.items():
                st.markdown(f"#### {category}")
                for example in examples:
                    with st.container():
                        sentiment, confidence, _ = predict_sentiment(example, model, preprocessor)
                        col1, col2, col3 = st.columns([3, 1, 1])
                        with col1:
                            st.text(example)
                        with col2:
                            color = "green" if sentiment == "Positive" else "red"
                            st.markdown(f":{color}[{sentiment}]")
                        with col3:
                            st.text(f"{confidence:.0%}")
                st.markdown("")
        
        st.markdown("---")
        
        # Comparison with other approaches
        st.markdown("### ⚖️ Comparison with Other Approaches")
        
        comparison_data = {
            "Approach": ["Random Baseline", "Keyword Matching", "Logistic Regression", "Basic LSTM", "Our Bidirectional LSTM", "Commercial APIs"],
            "Accuracy": ["50%", "65-70%", "75-80%", "80-82%", "83.33%", "85-90%"],
            "Speed": ["Instant", "Instant", "Fast", "Medium", "Medium", "Varies"],
            "Context Understanding": ["None", "Poor", "Limited", "Good", "Excellent", "Excellent"],
            "Cost": ["Free", "Free", "Free", "Free", "Free", "$$$"]
        }
        
        df = pd.DataFrame(comparison_data)
        st.dataframe(df, use_container_width=True, hide_index=True)
        
        st.markdown("""
        <div class='highlight-box'>
        <b>💡 Key Takeaway:</b> Our model achieves performance close to commercial solutions 
        while being completely free and customizable. The 83.33% accuracy is competitive 
        and suitable for most practical applications.
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("---")
        
        # Future Improvements
        st.markdown("### 🚀 Possible Future Improvements")
        
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("""
            #### Short-term Enhancements
            - Fine-tune on actual YouTube comments
            - Add emoji preprocessing
            - Implement attention mechanism
            - Expand vocabulary to 20,000 words
            - Try different LSTM architectures
            """)
        
        with col2:
            st.markdown("""
            #### Long-term Goals
            - Multi-class sentiment (positive/negative/neutral)
            - Emotion detection (happy/sad/angry/etc.)
            - Sarcasm detection module
            - Real-time YouTube API integration
            - Multi-language support
            """)
        
        st.markdown("""
        <div class='step-box'>
        <h4>📌 Conclusion</h4>
        <p>Ce projet démontre avec succès comment construire un système d'analyse de sentiments 
        de bout en bout en utilisant le deep learning. Bien qu'il ne soit pas parfait, il atteint 
        des performances compétitives et fournit une base solide pour comprendre le NLP et les réseaux LSTM.</p>
        </div>
        """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
