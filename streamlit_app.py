"""Point d'entrée de l'interface Streamlit d'Event Planner Agent.

Lancement : streamlit run streamlit_app.py
Le terminal Rich (python main.py) reste disponible et partage les mêmes conversations.
"""

import streamlit as st

from view.streamlit_view import render


# Barre latérale ouverte à ~1/3 d'un écran de portable (redimensionnable) ; masquée sur mobile.
st.set_page_config(page_title="Event Planner Agent", page_icon="🎉", layout="wide", initial_sidebar_state=420)
render()
