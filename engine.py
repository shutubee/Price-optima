import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

def generate(seed=42):
    rng=np.random.default_rng(seed); rows=[]
    for name,base,cost,elasticity,volume in [('Analytical instrument',120000,70000,-1.8,35),('Laboratory centrifuge',45000,25000,-2.2,80),('Reagent kit',3500,1400,-1.4,500),('Consumables pack',1200,500,-2.6,900)]:
        for t,date in enumerate(pd.date_range('2023-01-01',periods=48,freq='MS')):
            price=base*rng.uniform(.78,1.22); competitor=base*rng.uniform(.85,1.15)
            demand=volume*(price/base)**elasticity*(competitor/base)**.7*np.exp(.004*t+.12*np.sin(2*np.pi*t/12)+rng.normal(0,.07))
            rows.append([name,date,t,price,competitor,cost,max(1,round(demand))])
    return pd.DataFrame(rows,columns=['product','date','month','price','competitor','cost','units'])

def features(price,competitor,month):
    return np.column_stack([np.log(price),np.log(competitor),month,np.sin(2*np.pi*month/12),np.cos(2*np.pi*month/12)])

def fit(df):
    df=df.sort_values('month'); train=df.iloc[:-8]; test=df.iloc[-8:]
    def x(d): return features(d.price,d.competitor,d.month)
    m=LinearRegression().fit(x(train),np.log(train.units)); mae=mean_absolute_error(test.units,np.exp(m.predict(x(test))))
    m.fit(x(df),np.log(df.units)); return m,mae

def scenarios(model,prices,competitor,month,cost):
    prices=np.asarray(prices); units=np.exp(model.predict(features(prices,np.full(len(prices),competitor),np.full(len(prices),month))))
    return pd.DataFrame({'price':prices,'forecast_units':units,'revenue':prices*units,'gross_profit':(prices-cost)*units,'margin_pct':100*(prices-cost)/prices})