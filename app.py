import pickle
import pandas as pd
import streamlit as st

st.set_page_config(page_title='Obesity Classification App', page_icon='⚖️', layout='centered')

@st.cache_resource
def load_bundle():
    with open('models/obesity_model_bundle.pkl', 'rb') as file:
        return pickle.load(file)

bundle = load_bundle()
scaler = bundle['scaler']
feature_mappings = bundle['feature_mappings']
feature_cols = bundle['feature_cols']
class_names = bundle['class_names']
models = bundle['models']
results = bundle['results']

options = {col: list(mapping.keys()) for col, mapping in feature_mappings.items()}

st.title('Aplikasi Web Klasifikasi Obesity')
st.write('Aplikasi ini memprediksi kategori tingkat obesitas berdasarkan data pola makan, aktivitas fisik, dan kebiasaan harian pengguna.')

with st.sidebar:
    st.header('Pilih Model')
    selected_model_name = st.selectbox('Model Machine Learning', list(models.keys()))
    st.caption(f"Akurasi data testing: {results[selected_model_name]['accuracy']:.4f}")
    with st.expander('Best Hyperparameter'):
        st.json(results[selected_model_name]['best_params'])

st.subheader('Input Data Pengguna')

col1, col2 = st.columns(2)

inputs = {}
with col1:
    inputs['Gender'] = st.selectbox('Gender', options['Gender'])
    inputs['Age'] = st.number_input('Age', min_value=1.0, max_value=100.0, value=21.0, step=1.0)
    inputs['Height'] = st.number_input('Height / Tinggi Badan (meter)', min_value=1.0, max_value=2.5, value=1.70, step=0.01)
    inputs['Weight'] = st.number_input('Weight / Berat Badan (kg)', min_value=20.0, max_value=250.0, value=70.0, step=1.0)
    inputs['family_history'] = st.selectbox('Riwayat keluarga overweight?', options['family_history'])
    inputs['FAVC'] = st.selectbox('Sering konsumsi makanan tinggi kalori?', options['FAVC'])
    inputs['FCVC'] = st.slider('Frekuensi konsumsi sayur (FCVC)', 1.0, 3.0, 2.0, 0.1)
    inputs['NCP'] = st.slider('Jumlah makan utama per hari (NCP)', 1.0, 4.0, 3.0, 0.1)

with col2:
    inputs['CAEC'] = st.selectbox('Konsumsi makanan di antara jam makan (CAEC)', options['CAEC'])
    inputs['SMOKE'] = st.selectbox('Merokok?', options['SMOKE'])
    inputs['CH2O'] = st.slider('Konsumsi air harian (CH2O)', 1.0, 3.0, 2.0, 0.1)
    inputs['SCC'] = st.selectbox('Memantau konsumsi kalori?', options['SCC'])
    inputs['FAF'] = st.slider('Frekuensi aktivitas fisik (FAF)', 0.0, 3.0, 1.0, 0.1)
    inputs['TUE'] = st.slider('Waktu penggunaan teknologi (TUE)', 0.0, 2.0, 1.0, 0.1)
    inputs['CALC'] = st.selectbox('Konsumsi alkohol (CALC)', options['CALC'])
    inputs['MTRANS'] = st.selectbox('Transportasi utama (MTRANS)', options['MTRANS'])

if st.button('Prediksi Obesity', type='primary'):
    encoded_input = inputs.copy()

    for col, mapping in feature_mappings.items():
        encoded_input[col] = mapping[encoded_input[col]]

    input_df = pd.DataFrame([encoded_input])[feature_cols]
    input_scaled = scaler.transform(input_df)

    model = models[selected_model_name]
    prediction_label = model.predict(input_scaled)[0]

    st.success(f'Hasil Prediksi: {prediction_label}')

    if hasattr(model, 'predict_proba'):
        probabilities = model.predict_proba(input_scaled)[0]
        prob_df = pd.DataFrame({
            'Kelas Obesity': model.classes_,
            'Probabilitas': probabilities
        }).sort_values('Probabilitas', ascending=False)
        st.subheader('Probabilitas Prediksi')
        st.dataframe(prob_df, use_container_width=True)

st.divider()
st.subheader('Keterangan Kelas Target')
st.write(', '.join(class_names))
