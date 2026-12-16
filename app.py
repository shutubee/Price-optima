import streamlit as st
import numpy as np
import pandas as pd
from engine import generate,fit,scenarios
st.set_page_config(page_title='PriceOptima',layout='wide')
st.title('PriceOptima | Pricing Intelligence')
st.caption('Scientific equipment • Synthetic demonstration data • INR')
data=generate(); product=st.sidebar.selectbox('Product',data['product'].unique()); df=data[data['product']==product]; model,mae=fit(df); last=df.iloc[-1]; base=float(df.price.median()); cost=float(last.cost)
competitor=st.sidebar.number_input('Competitor price (₹)',min_value=1.,value=float(round(last.competitor,2)))
current=st.sidebar.number_input('Current list price (₹)',min_value=1.,value=float(round(last.price,2)))
discount=st.sidebar.slider('Proposed discount (%)',0,40,10); margin=st.sidebar.slider('Minimum gross margin (%)',0,60,20); objective=st.sidebar.radio('Optimize for',['gross_profit','revenue'])
month=int(last.month)+1; grid=scenarios(model,np.linspace(base*.78,base*1.22,301),competitor,month,cost); feasible=grid[grid.margin_pct>=margin]; baseline=scenarios(model,[current,current*(1-discount/100)],competitor,month,cost)
a,b,c=st.columns(3); a.metric('Estimated own-price elasticity',f'{model.coef_[0]:.2f}'); b.metric('Holdout MAE (units)',f'{mae:.1f}'); c.metric('Unit cost',f'₹{cost:,.0f}')
if feasible.empty: st.warning('No feasible price in the historical simulation range at this margin constraint.')
else:
    best=feasible.loc[feasible[objective].idxmax()]; a,b,c=st.columns(3); a.metric('Recommended price',f'₹{best.price:,.0f}'); b.metric('Forecast revenue',f'₹{best.revenue:,.0f}'); c.metric('Forecast gross profit',f'₹{best.gross_profit:,.0f}')
    st.caption('Grid-search optimum within the simulated historical price range; not a causal estimate.')
st.subheader('Price sensitivity'); st.line_chart(grid.set_index('price')[['revenue','gross_profit']]); st.line_chart(grid.set_index('price')['forecast_units'])
st.subheader('Discount comparison'); baseline.index=['Current','Discounted']; st.dataframe(baseline.round(2));
if not base*.78<=current*(1-discount/100)<=base*1.22 or not base*.78<=current<=base*1.22: st.warning('One or more scenario prices are outside the simulated training range; extrapolation is unreliable.')
st.subheader('Historical demand'); st.line_chart(df.set_index('date')['units']); st.dataframe(df); st.download_button('Export scenario CSV',grid.to_csv(index=False),'pricing_scenarios.csv'); st.download_button('Export synthetic data',data.to_csv(index=False),'synthetic_sales.csv')
st.caption('Forecasts are conditional on competitor price and a log-linear model. Gross profit excludes overhead, taxes and other costs. Synthetic data does not establish real market performance.')