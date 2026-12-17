# app/app.py
import streamlit as st
st.set_page_config(page_title="QuanTool", layout="wide")
st.title("QuanTool : régimes de marché et allocation")
st.warning("Prototype scientifique. Ce n'est pas un conseil en investissement. "
           "Les performances simulées ne garantissent pas les performances futures.")
st.write("Utilise le menu de gauche pour naviguer : Données, Régimes, Backtest.")