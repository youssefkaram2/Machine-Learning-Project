import streamlit as st
from tab_a import show_tab_a
from tab_b import show_tab_b
from tab_c import show_tab_c

st.set_page_config(page_title="ML Project", layout="wide")
st.title("Machine Learning Project")

tab_a, tab_b, tab_c = st.tabs(["A: Car price", "B: Flower images", "C: Text"])

with tab_a:
    show_tab_a()
with tab_b:
    show_tab_b()
with tab_c:
    show_tab_c()