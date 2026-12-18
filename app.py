import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="Assistant d'orientation")
st.title("Assistant d'orientation")
st.caption("Décrivez votre besoin : je vous oriente vers les formations du catalogue.")

if "messages" not in st.session_state:
    st.session_state.messages = []

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["contenu"])
        for s in m.get("sources", []):
            st.caption(f"Source : [{s['id']}] {s['titre']}")

question = st.chat_input("Ex. : je veux apprendre à analyser des données")
if question:
    st.session_state.messages.append({"role": "user", "contenu": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Recherche en cours..."):
            try:
                r = requests.post(f"{API_URL}/chat", json={"question": question}, timeout=60)
                if r.status_code == 422:
                    data = {"reponse": "Votre message doit contenir entre 2 et 500 caractères.", "sources": []}
                else:
                    r.raise_for_status()
                    data = r.json()
            except requests.RequestException:
                data = {"reponse": "Le service est indisponible pour le moment. Réessayez plus tard.", "sources": []}
        st.markdown(data["reponse"])
        for s in data["sources"]:
            st.caption(f"Source : [{s['id']}] {s['titre']}")
    st.session_state.messages.append({"role": "assistant", "contenu": data["reponse"], "sources": data["sources"]})