import streamlit as st
import pandas as pd
import numpy as np
from math import sqrt

st.title("Pratikum AI (Streamlit)")
st.subheader("Upload Dataset (CSV)")
uploaded_file = st.file_uploader("Upload file CSV", type=["csv"])

if uploaded_file:
    data = pd.read_csv(uploaded_file)
    st.write("Dataset:")
    st.dataframe(data)
else:
    data = pd.DataFrame({
        'x': [1,2,3,6,7],
        'y': [2,3,3,5,6],
        'label': ['A','A','B','B','B']
    })
    st.write("Dataset Default:")
    st.dataframe(data)

st.subheader("Pilih Kolom")

numeric_columns = data.select_dtypes(include=np.number).columns.tolist()
if len(numeric_columns) < 2:
    st.error("Dataset harus memiliki minimal 2 kolom numerik untuk fitur X dan Y.")
    st.stop()

feature_x = st.selectbox("Pilih fitur X", numeric_columns)
feature_y = st.selectbox("Pilih fitur Y", numeric_columns)
label_col = st.selectbox("Pilih label", data.columns)


st.subheader("Input Data Baru")

input_x = st.number_input("Input X")
input_y = st.number_input("Input Y")
k = st.number_input("Nilai K", min_value=1, value=3)


def euclidean_distance(a, b):
    return sqrt((a[0] - b[0])**2 + (a[1] - b[1])**2)


if st.button("Proses KNN"):
    distances = []

    for i in range(len(data)):
        dist = euclidean_distance(
            (data.iloc[i][feature_x], data.iloc[i][feature_y]),
            (input_x, input_y)
        )
        distances.append((dist, data.iloc[i][label_col]))

    
    distances.sort(key=lambda x: x[0])

   
    neighbors = distances[:k]

    st.write("Tetangga Terdekat:")
    st.write(neighbors)

   
    votes = {}
    for d in neighbors:
        label = d[1]
        votes[label] = votes.get(label, 0) + 1

    result = max(votes, key=votes.get)

    st.success(f"Hasil Klasifikasi: {result}")

st.subheader("Visualisasi Data")
st.scatter_chart(data[[feature_x, feature_y]])
