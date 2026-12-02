from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

from inference import NUMERIC, CATEGORICAL, FEATURES, load_bundle, predict_prices

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title='Стоимость автомобиля', layout='wide')
st.title('Оценка стоимости автомобиля')
st.caption('Учебная линейная модель. Цена в единицах selling_price исходных данных.')

if not (ROOT / 'model.pickle').exists() or not (ROOT / 'eda_train.csv').exists():
    st.error('Нет model.pickle или eda_train.csv. Сначала выполните ноутбук.')
    st.stop()

@st.cache_resource
def get_model():
    return load_bundle(ROOT / 'model.pickle')

@st.cache_data
def get_data():
    return pd.read_csv(ROOT / 'eda_train.csv')

bundle = get_model()
eda = get_data()
st.write('Модель:', bundle['model_name'])
eda_tab, predict_tab, coef_tab = st.tabs(['Данные', 'Прогноз', 'Коэффициенты'])

with eda_tab:
    left, right = st.columns(2)
    with left:
        feature = st.selectbox('Распределение признака', ['selling_price'] + NUMERIC)
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.histplot(eda[feature], bins=35, color="steelblue", ax=ax)
        st.pyplot(fig)
        plt.close(fig)
    with right:
        feature = st.selectbox('Связь с ценой', NUMERIC, index=4)
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.scatter(eda[feature], eda['selling_price'], s=8, alpha=.3)
        ax.set(xlabel=feature, ylabel='selling_price')
        st.pyplot(fig)
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(eda[NUMERIC + ['selling_price']].corr(), annot=True, fmt='.2f',
                cmap='vlag', center=0, vmin=-1, vmax=1, ax=ax)
    st.pyplot(fig)
    plt.close(fig)
    st.caption('Все графики построены на очищенном train.')

with predict_tab:
    def show_predictions(frame):
        missing = [col for col in FEATURES if col not in frame]
        if missing:
            st.error('Нет столбцов: ' + ', '.join(missing))
            return
        if frame.empty:
            st.warning('В таблице нет строк.')
            return
        try:
            predictions = predict_prices(bundle, frame)
        except (ValueError, TypeError) as exc:
            st.error(f'Не удалось рассчитать прогноз: {exc}')
            return
        if not np.isfinite(predictions).all():
            st.error('Некорректные значения прогноза.')
            return
        if (predictions < 0).any():
            st.warning('Есть отрицательные прогнозы. Линейная модель может давать такие значения.')
        output = frame.copy()
        output['predicted_price'] = predictions
        if len(frame) == 1:
            st.metric('Прогноз цены', f'{predictions[0]:,.0f}'.replace(',', ' '))
        st.dataframe(output)
        st.download_button('Скачать прогнозы', output.to_csv(index=False), 'predictions.csv', 'text/csv')

    mode = st.radio('Способ ввода', ['Один автомобиль', 'CSV'], horizontal=True)
    if mode == 'Один автомобиль':
        with st.form('car'):
            row = {}
            for col in NUMERIC:
                median = bundle['medians'][col]
                if col in ('year', 'engine', 'seats', 'km_driven'):
                    row[col] = st.number_input(col, min_value=0, value=int(median), step=1)
                else:
                    row[col] = st.number_input(col, min_value=0., value=float(median))
            for col in CATEGORICAL:
                row[col] = st.selectbox(col, bundle['categories'][col])
            submitted = st.form_submit_button('Рассчитать цену')
        if submitted:
            show_predictions(pd.DataFrame([row]))
    else:
        st.caption('Нужны столбцы: ' + ', '.join(FEATURES) + '. Пропуски заполняются обучающими статистиками. Новые категории кодируются нулями.')
        st.download_button('Шаблон CSV', eda[FEATURES].head(1).to_csv(index=False), 'example.csv', 'text/csv')
        uploaded = st.file_uploader('CSV-файл', type='csv')
        if uploaded is not None:
            try:
                frame = pd.read_csv(uploaded)
            except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as exc:
                st.error(f'Ошибка чтения CSV: {exc}')
            else:
                show_predictions(frame)

with coef_tab:
    weights = pd.Series(bundle['coefficients'])
    numeric_weights = weights[weights.index.str.startswith('num__')]
    categorical_weights = weights[~weights.index.str.startswith('num__')]
    for title, series in [('Числовые признаки', numeric_weights), ('Категориальные признаки и seats', categorical_weights)]:
        st.subheader(title)
        series = series.sort_values()
        fig, ax = plt.subplots(figsize=(8, max(3, .35 * len(series))))
        series.plot.barh(ax=ax)
        ax.axvline(0, color='black', linewidth=.8)
        ax.set_xlabel('Коэффициент')
        st.pyplot(fig)
        plt.close(fig)
    st.caption('У числовых признаков вес относится к одному стандартному отклонению. У категорий вес показывает отличие от базовой категории. Шкалы не следует сравнивать напрямую.')
