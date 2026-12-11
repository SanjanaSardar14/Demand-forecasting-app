import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

st.title('Store-Item Demand Forecast (Oct to Dec 2017 holdout)')
df = pd.read_csv('forecasts.csv', parse_dates=['date'])

store = st.selectbox('Store', sorted(df['store'].unique()))
item = st.selectbox('Item', sorted(df[df['store'] == store]['item'].unique()))
models = st.multiselect('Models', ['naive', 'prophet', 'xgb'], default=['naive', 'prophet', 'xgb'])

d = df[(df['store'] == store) & (df['item'] == item)]

fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(d['date'], d['actual'], color='black', label='actual')
for m in models:
    ax.plot(d['date'], d[m], label=m, alpha=0.8)
ax.legend()
st.pyplot(fig)

rows = []
for m in models:
    err = d['actual'] - d[m]
    rows.append({'model': m, 'MAE': err.abs().mean(), 'RMSE': (err ** 2).mean() ** 0.5})
st.table(pd.DataFrame(rows).round(2))
