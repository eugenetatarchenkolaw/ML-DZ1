from pathlib import Path
import pickle

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import streamlit as st

from inference import NUMERIC, CATEGORICAL, FEATURES, load_bundle, predict_prices

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title='Стоимость автомобиля', layout='wide')
st.title('Оценка стоимости автомобиля')
st.caption('Линейная регрессия для подержанных автомобилей. Цена в единицах selling_price.')


@st.cache_resource
def get_model():
    return load_bundle(ROOT / 'model.pickle')


@st.cache_data
def read_table(filename):
    return pd.read_csv(ROOT / filename)


# Версия модели зафиксирована при обучении. Не загружаем pickle из пользовательского CSV.
if sklearn.__version__ != '1.7.2':
    st.error(f'Модель обучена на scikit-learn 1.7.2, установлена {sklearn.__version__}. Проверьте requirements.txt.')
    st.stop()

try:
    bundle = get_model()
except (OSError, pickle.UnpicklingError, EOFError, ImportError, AttributeError, ValueError) as exc:
    st.error(f'Не удалось загрузить model.pickle: {exc}')
    st.stop()

st.write('Модель:', bundle['model_name'])
st.caption(f"Ridge, alpha = {bundle['pipeline'].named_steps['model'].alpha:g}")

# Данные для графиков не нужны для предсказания.
eda = None
if (ROOT / 'eda_train.csv').is_file():
    try:
        data = read_table('eda_train.csv')
        if not data.empty and set(FEATURES + ['selling_price']).issubset(data.columns):
            eda = data
    except (OSError, ValueError) as exc:
        st.warning(f'Не удалось прочитать данные EDA: {exc}')

if (ROOT / 'metrics.csv').is_file():
    try:
        metrics = read_table('metrics.csv').set_index('model')
        row = metrics.loc[bundle['model_name']]
        a, b, c = st.columns(3)
        a.metric('R² test', f"{row['R2 test']:.4f}")
        b.metric('RMSE test', f"{np.sqrt(row['MSE test']):,.0f}".replace(',', ' '))
        c.metric('Ошибка не более 10%', f"{row['Business test']:.1%}")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        st.warning(f'Таблица метрик недоступна: {exc}')

predict_tab, eda_tab, coef_tab = st.tabs(['Прогноз', 'Данные', 'Коэффициенты'])


def show_predictions(frame):
    missing = [col for col in FEATURES if col not in frame.columns]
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
        st.error('Модель вернула некорректные числа.')
        return
    if (predictions < 0).any():
        st.warning('Есть отрицательные прогнозы. Это ограничение линейной модели; цены не обрезаны.')
    output = frame.copy()
    output['predicted_price'] = predictions
    if len(frame) == 1:
        st.metric('Прогноз цены', f'{predictions[0]:,.0f}'.replace(',', ' '))
    st.dataframe(output)
    st.download_button('Скачать прогнозы', output.to_csv(index=False), 'predictions.csv',
                       'text/csv', on_click='ignore')


with predict_tab:
    mode = st.radio('Способ ввода', ['Один автомобиль', 'CSV'], horizontal=True)
    if mode == 'Один автомобиль':
        labels = {'year': 'Год выпуска', 'km_driven': 'Пробег, км',
                  'mileage': 'Экономичность (kmpl / km/kg)', 'engine': 'Объём двигателя, см³',
                  'max_power': 'Мощность, bhp', 'seats': 'Число мест',
                  'fuel': 'Топливо', 'seller_type': 'Тип продавца',
                  'transmission': 'Коробка передач', 'owner': 'Владельцы'}
        with st.form('car'):
            row = {}
            for col in NUMERIC:
                median = bundle['medians'][col]
                if col in ('year', 'engine', 'seats', 'km_driven'):
                    row[col] = st.number_input(labels[col], min_value=0, value=int(median), step=1)
                else:
                    row[col] = st.number_input(labels[col], min_value=0.0, value=float(median))
            for col in CATEGORICAL:
                row[col] = st.selectbox(labels[col], bundle['categories'][col])
            submitted = st.form_submit_button('Рассчитать цену')
        if submitted:
            st.session_state['car_prediction'] = row
        if 'car_prediction' in st.session_state:
            show_predictions(pd.DataFrame([st.session_state['car_prediction']]))
    else:
        st.caption('CSV с запятыми. Нужны столбцы: ' + ', '.join(FEATURES) +
                   '. Пропуски заполняются пайплайном; неизвестные категории кодируются нулями.')
        example = {col: bundle['medians'][col] for col in NUMERIC}
        example.update({col: bundle['categories'][col][0] for col in CATEGORICAL})
        template = pd.DataFrame([example])[FEATURES]
        st.download_button('Шаблон CSV', template.to_csv(index=False), 'example.csv',
                           'text/csv', on_click='ignore')
        uploaded = st.file_uploader('CSV-файл', type='csv')
        if uploaded is not None:
            try:
                frame = pd.read_csv(uploaded)
            except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as exc:
                st.error(f'Ошибка чтения CSV: {exc}')
            else:
                show_predictions(frame)

with eda_tab:
    if eda is None:
        st.warning('Для графиков добавьте eda_train.csv в корень репозитория. Прогнозы доступны и без этого файла.')
    else:
        st.caption(f'Очищенная обучающая выборка: {len(eda):,} строк.'.replace(',', ' '))
        left, right = st.columns(2)
        with left:
            feature = st.selectbox('Распределение признака', ['selling_price'] + NUMERIC)
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.hist(eda[feature].dropna(), bins=35, color='steelblue')
            ax.set(xlabel=feature, ylabel='Число машин')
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
        corr = eda[NUMERIC + ['selling_price']].corr()
        image = ax.imshow(corr, cmap='coolwarm', vmin=-1, vmax=1)
        ax.set_xticks(range(len(corr)), corr.columns, rotation=45, ha='right')
        ax.set_yticks(range(len(corr)), corr.index)
        for i in range(len(corr)):
            for j in range(len(corr)):
                ax.text(j, i, f'{corr.iloc[i, j]:.2f}', ha='center', va='center')
        fig.colorbar(image, ax=ax)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

with coef_tab:
    weights = pd.Series(bundle['coefficients'])
    numeric = weights[weights.index.str.startswith('num__')]
    categorical = weights[~weights.index.str.startswith('num__')]
    for title, series in [('Числовые признаки', numeric), ('Категории и число мест', categorical)]:
        st.subheader(title)
        fig, ax = plt.subplots(figsize=(9, max(3, .38 * len(series))))
        series.sort_values().plot.barh(ax=ax)
        ax.axvline(0, color='black', linewidth=.8)
        ax.set_xlabel('Изменение прогнозируемой цены')
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    st.caption('Числовые коэффициенты относятся к одному стандартному отклонению, '
               'категориальные — к отличию от базовой категории. Эти шкалы различаются.')
