from pathlib import Path
import numpy as np
import pandas as pd

OUT=Path("outputs"); OUT.mkdir(exist_ok=True)
rng=np.random.default_rng(23)
n=180
products=pd.DataFrame({
    "sku":[f"SKU{i:04}" for i in range(n)],
    "category":rng.choice(["Electronics","Home","Grocery","Fashion"],n),
    "unit_cost":rng.uniform(3,120,n).round(2),
    "lead_time_days":rng.integers(3,30,n),
    "on_hand":rng.integers(0,400,n),
    "supplier":[f"S{j:02}" for j in rng.integers(1,16,n)]
})
months=pd.date_range("2025-01-01",periods=12,freq="MS")
demand=pd.DataFrame([(sku,m,int(rng.poisson(35))) for sku in products.sku for m in months],
                    columns=["sku","month","units_sold"])
stats=demand.groupby("sku").agg(avg_monthly_demand=("units_sold","mean"),
    demand_std=("units_sold","std"),annual_units=("units_sold","sum")).reset_index()
df=products.merge(stats,on="sku")
df["annual_consumption_value"]=df.annual_units*df.unit_cost
df=df.sort_values("annual_consumption_value",ascending=False)
df["value_share"]=df.annual_consumption_value/df.annual_consumption_value.sum()
df["cumulative_share"]=df.value_share.cumsum()
df["abc_class"]=np.select([df.cumulative_share<=.80,df.cumulative_share<=.95],["A","B"],default="C")
# 95% service-level z-score approximation; lead time converted to months
lead_months=df.lead_time_days/30
df["safety_stock"]=1.645*df.demand_std*np.sqrt(lead_months)
df["reorder_point"]=df.avg_monthly_demand*lead_months+df.safety_stock
df["reorder_recommendation"]=(df.on_hand<df.reorder_point)
df["months_of_cover"]=df.on_hand/df.avg_monthly_demand.replace(0,np.nan)
df.to_csv(OUT/"inventory_recommendations.csv",index=False)
supplier=df.groupby("supplier").agg(
    skus=("sku","nunique"), inventory_value=("annual_consumption_value","sum"),
    avg_lead_time=("lead_time_days","mean")
).reset_index()
supplier.to_csv(OUT/"supplier_scorecard.csv",index=False)
demand.to_csv(OUT/"monthly_demand.csv",index=False)
print(df[["sku","abc_class","on_hand","reorder_point","reorder_recommendation"]].head(10).to_string(index=False))
