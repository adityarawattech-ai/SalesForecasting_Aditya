import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from prophet import Prophet
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

st.set_page_config(page_title="Sales Analytics Hub", layout="wide")

# ==========================================
# 1. Data Loading & Caching
# ==========================================
@st.cache_data
def load_data():
    df = pd.read_csv('train.csv', parse_dates=['Order Date', 'Ship Date'], dayfirst=True)
    return df

df = load_data()

# ==========================================
# 2. Sidebar Navigation & Global Filters
# ==========================================
st.sidebar.title("Navigation")
page = st.sidebar.radio("Select Page:", 
    ["Sales Dashboard", "Forecast Explorer", "Anomaly Report", "Demand Segments"])

st.sidebar.markdown("---")
st.sidebar.header("Global Filters")
selected_category = st.sidebar.multiselect("Category", df['Category'].unique(), default=df['Category'].unique())
selected_region = st.sidebar.multiselect("Region", df['Region'].unique(), default=df['Region'].unique())

# Filter data
filtered_df = df[(df['Category'].isin(selected_category)) & (df['Region'].isin(selected_region))]

if filtered_df.empty:
    st.warning("No data available for the selected filters.")
    st.stop()

# ==========================================
# Page 1: Sales Dashboard
# ==========================================
if page == "Sales Dashboard":
    st.title("Sales Dashboard")
    st.markdown("Explore historical sales performance across different time granularities.")
    
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Sales", f"${filtered_df['Sales'].sum():,.0f}")
    col2.metric("Total Orders", f"{filtered_df['Order ID'].nunique():,}")
    col3.metric("Avg Order Value", f"${filtered_df['Sales'].sum()/filtered_df['Order ID'].nunique():,.2f}")
    
    # Monthly Sales Chart
    monthly_sales = filtered_df.set_index('Order Date')['Sales'].resample('MS').sum().reset_index()
    fig1 = px.line(monthly_sales, x='Order Date', y='Sales', title='Monthly Sales Trend', markers=True)
    st.plotly_chart(fig1, use_container_width=True)
    
    # Sales by Sub-Category
    subcat_sales = filtered_df.groupby('Sub-Category')['Sales'].sum().reset_index().sort_values('Sales', ascending=False)
    fig2 = px.bar(subcat_sales, x='Sales', y='Sub-Category', orientation='h', title='Sales by Sub-Category')
    st.plotly_chart(fig2, use_container_width=True)

# ==========================================
# Page 2: Forecast Explorer
# ==========================================
elif page == "Forecast Explorer":
    st.title("Forecast Explorer")
    st.markdown("Dynamic sales forecasting using Prophet.")
    
    horizon = st.sidebar.slider("Forecast Horizon (Months)", min_value=1, max_value=24, value=12)
    
    daily_sales = filtered_df.set_index('Order Date')['Sales'].resample('D').sum().reset_index()
    daily_sales.columns = ['ds', 'y']
    
    with st.spinner("Training forecast model..."):
        m = Prophet(seasonality_mode='multiplicative', yearly_seasonality=True, weekly_seasonality=True, daily_seasonality=False)
        m.fit(daily_sales)
        future = m.make_future_dataframe(periods=horizon * 30, freq='D')
        forecast = m.predict(future)
    
    st.subheader(f"{horizon}-Month Revenue Forecast")
    
    fig = go.Figure()
    # Actuals
    fig.add_trace(go.Scatter(x=daily_sales['ds'], y=daily_sales['y'], mode='markers', name='Actuals', marker=dict(color='black', size=4)))
    # Forecast
    fig.add_trace(go.Scatter(x=forecast['ds'], y=forecast['yhat'], mode='lines', name='Forecast', line=dict(color='blue')))
    # Confidence Interval
    fig.add_trace(go.Scatter(x=forecast['ds'].tolist() + forecast['ds'][::-1].tolist(),
                             y=forecast['yhat_upper'].tolist() + forecast['yhat_lower'][::-1].tolist(),
                             fill='toself', fillcolor='rgba(0,0,255,0.2)', line=dict(color='rgba(255,255,255,0)'),
                             hoverinfo="skip", showlegend=True, name='Uncertainty Interval'))
    st.plotly_chart(fig, use_container_width=True)
    
    # Component plots
    st.subheader("Forecast Components")
    col1, col2 = st.columns(2)
    with col1:
        fig_trend = px.line(forecast, x='ds', y='trend', title='Underlying Trend')
        st.plotly_chart(fig_trend, use_container_width=True)
    with col2:
        if 'yearly' in forecast.columns:
            yearly_subset = forecast.iloc[:365]
            fig_year = px.line(yearly_subset, x='ds', y='yearly', title='Yearly Seasonality Multiplier')
            fig_year.update_xaxes(tickformat="%b")
            st.plotly_chart(fig_year, use_container_width=True)

# ==========================================
# Page 3: Anomaly Report
# ==========================================
elif page == "Anomaly Report":
    st.title("Anomaly Report")
    st.markdown("Automatically detect unusual spikes or drops in weekly sales using Isolation Forest.")
    
    weekly_sales = filtered_df.set_index('Order Date')['Sales'].resample('W-MON').sum().reset_index()
    weekly_sales['Month'] = weekly_sales['Order Date'].dt.month
    weekly_sales['Lag1'] = weekly_sales['Sales'].shift(1).fillna(method='bfill')
    
    contamination = st.sidebar.slider("Anomaly Sensitivity", min_value=0.01, max_value=0.15, value=0.05, step=0.01)
    
    iso = IsolationForest(contamination=contamination, random_state=42)
    weekly_sales['Anomaly'] = iso.fit_predict(weekly_sales[['Sales', 'Month', 'Lag1']])
    
    anomalies = weekly_sales[weekly_sales['Anomaly'] == -1]
    
    fig = px.line(weekly_sales, x='Order Date', y='Sales', title='Weekly Sales Anomalies')
    fig.add_trace(go.Scatter(x=anomalies['Order Date'], y=anomalies['Sales'], mode='markers', 
                             marker=dict(color='red', size=10), name='Anomaly'))
    st.plotly_chart(fig, use_container_width=True)
    
    st.subheader("Detected Anomalies")
    st.dataframe(anomalies[['Order Date', 'Sales']].sort_values('Sales', ascending=False).reset_index(drop=True))

# ==========================================
# Page 4: Demand Segments
# ==========================================
elif page == "Demand Segments":
    st.title("Demand Segments (Clustering)")
    st.markdown("Group sub-categories by sales velocity, growth, and volatility to tailor inventory strategies.")
    
    # Feature Engineering for sub-categories
    vol = filtered_df.groupby('Sub-Category')['Sales'].sum()
    aov = filtered_df.groupby('Sub-Category')['Sales'].sum() / filtered_df.groupby('Sub-Category')['Order ID'].nunique()
    monthly = filtered_df.groupby(['Sub-Category', pd.Grouper(key='Order Date', freq='MS')])['Sales'].sum().unstack(level=0).fillna(0)
    volatility = monthly.std() / monthly.mean()
    
    df_17 = filtered_df[filtered_df['Order Date'].dt.year == 2017].groupby('Sub-Category')['Sales'].sum()
    df_18 = filtered_df[filtered_df['Order Date'].dt.year == 2018].groupby('Sub-Category')['Sales'].sum()
    growth = ((df_18 - df_17) / df_17).fillna(0)
    
    cluster_df = pd.DataFrame({'Volume': vol, 'Growth': growth, 'Volatility': volatility, 'AOV': aov}).fillna(0)
    
    if len(cluster_df) < 4:
        st.warning("Not enough sub-categories available to cluster with the current filters.")
    else:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(cluster_df)
        
        km = KMeans(n_clusters=4, random_state=42, n_init=10)
        cluster_df['Cluster_ID'] = km.fit_predict(X_scaled)
        
        # PCA for viz
        pca = PCA(n_components=2, random_state=42)
        X_pca = pca.fit_transform(X_scaled)
        cluster_df['PCA1'] = X_pca[:, 0]
        cluster_df['PCA2'] = X_pca[:, 1]
        
        # Simple heuristic naming for the dashboard
        def get_label(cid):
            if cid == 0: return "High Volume Stable"
            if cid == 1: return "Low Volume Volatile"
            if cid == 2: return "Growing"
            return "Declining"
            
        cluster_df['Strategy Group'] = cluster_df['Cluster_ID'].apply(get_label)
        
        fig = px.scatter(cluster_df.reset_index(), x='PCA1', y='PCA2', color='Strategy Group', text='Sub-Category',
                         title="PCA Cluster Visualization", size_max=20)
        fig.update_traces(textposition='top center')
        st.plotly_chart(fig, use_container_width=True)
        
        st.subheader("Sub-Category Clustering Data")
        st.dataframe(cluster_df[['Volume', 'Growth', 'Volatility', 'AOV', 'Strategy Group']].sort_values('Strategy Group'))
