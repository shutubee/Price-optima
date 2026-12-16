from engine import generate,fit,scenarios
import numpy as np
for _,d in generate().groupby('product'):
    m,mae=fit(d); assert m.coef_[0]<0 and np.isfinite(mae)
    p=d.price.median(); s=scenarios(m,[p,p*1.1],p,48,d.cost.iloc[0]); assert s.forecast_units.iloc[0]>s.forecast_units.iloc[1]; assert np.allclose(s.revenue,s.price*s.forecast_units)
print('All four product smoke tests passed.')