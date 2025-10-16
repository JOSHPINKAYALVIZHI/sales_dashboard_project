import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from io import BytesIO
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score


st.set_page_config(page_title="Sales Dashboard", layout="wide")

st.title("Sales Dashboard")
st.write("Upload your sales data, explore trends, and forecast future sales.")


st.sidebar.header("Select Dataset")
dataset_choice = st.sidebar.radio(
    "Choose a dataset:",
    ("Upload CSV", "Sample Dataset 1", "Sample Dataset 2")
)

if dataset_choice == "Upload CSV":
    uploaded_file = st.sidebar.file_uploader("Upload your CSV", type=["csv"])
    if uploaded_file:
        df = pd.read_csv(uploaded_file)
    else:
        st.info("Please upload a CSV with columns: Date, Region, Category, Sales, Units Sold.")
        st.stop()
else:
   
    np.random.seed(42)
    dates = pd.date_range("2024-01-01", "2024-12-31", freq="D")
    regions = ["North", "South", "East", "West"]
    categories = ["Electronics", "Furniture", "Stationery", "Clothing"]

    def generate_sales_data(multiplier=1.0):
        data = {
            "Date": np.random.choice(dates, 300),
            "Region": np.random.choice(regions, 300),
            "Category": np.random.choice(categories, 300),
            "Sales": np.random.randint(1000, 100000, 300) * multiplier,
            "Units Sold": np.random.randint(1, 50, 300)
        }
        return pd.DataFrame(data)

    if dataset_choice == "Sample Dataset 1":
        df = generate_sales_data()
    else:
        df = generate_sales_data(1.5)


df.drop_duplicates(inplace=True)
df.dropna(subset=['Sales', 'Units Sold'], inplace=True)
df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
df.dropna(subset=['Date'], inplace=True)
df['Month'] = df['Date'].dt.month
df['Year'] = df['Date'].dt.year


st.sidebar.header("Filters")
year_filter = st.sidebar.multiselect("Year", sorted(df['Year'].unique()), default=list(df['Year'].unique()))
region_filter = st.sidebar.multiselect("Region", sorted(df['Region'].unique()), default=list(df['Region'].unique()))
category_filter = st.sidebar.multiselect("Category", sorted(df['Category'].unique()), default=list(df['Category'].unique()))

filtered_df = df[
    (df['Year'].isin(year_filter)) &
    (df['Region'].isin(region_filter)) &
    (df['Category'].isin(category_filter))
]


tab1, tab2, tab3, tab4 = st.tabs(["Overview", "Visualizations", "Forecast", "Data Table"])


with tab1:
    st.header("Key Metrics")
    col1, col2, col3 = st.columns(3)
    total_sales = filtered_df['Sales'].sum()
    total_units = filtered_df['Units Sold'].sum()
    avg_sales = filtered_df['Sales'].mean()

    col1.metric("Total Sales", f"₹{total_sales:,.0f}")
    col2.metric("Units Sold", f"{total_units:,}")
    col3.metric("Avg Sales per Transaction", f"₹{avg_sales:,.2f}")


with tab2:
    st.header("Sales Visualizations")
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Sales by Region")
        region_sales = filtered_df.groupby('Region')['Sales'].sum().reset_index()
        fig = px.bar(region_sales, x='Region', y='Sales', color='Region', text_auto=True)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Sales by Category")
        cat_sales = filtered_df.groupby('Category')['Sales'].sum().reset_index()
        fig = px.pie(cat_sales, names='Category', values='Sales', hole=0.3)
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Monthly Sales Trend")
    monthly_sales = filtered_df.groupby(['Year', 'Month'])['Sales'].sum().reset_index()
    fig = px.line(monthly_sales, x='Month', y='Sales', color='Year', markers=True)
    st.plotly_chart(fig, use_container_width=True)


with tab3:
    st.header("AI-Based Forecast (Next Month)")

    forecast_df = monthly_sales.copy()
    forecast_df['Time_Index'] = np.arange(len(forecast_df))

    if len(forecast_df) > 2:
        X = forecast_df[['Time_Index']]
        y = forecast_df['Sales']

        model = LinearRegression()
        model.fit(X, y)

        next_time = np.array([[forecast_df['Time_Index'].max() + 1]])
        next_sales = model.predict(next_time)[0]

        forecast_df['Predicted_Sales'] = model.predict(X)
        mae = mean_absolute_error(y, forecast_df['Predicted_Sales'])
        r2 = r2_score(y, forecast_df['Predicted_Sales'])

        st.write(f"Predicted Sales for Next Month: ₹{next_sales:,.0f}")
        st.write(f"Model Accuracy (R²): {r2:.2f} | MAE: ₹{mae:,.2f}")

        fig = px.line(forecast_df, x='Time_Index', y=['Sales', 'Predicted_Sales'],
                      labels={'value': 'Sales', 'Time_Index': 'Month Index'},
                      title="Actual vs Predicted Sales")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("Not enough data for forecast. Please upload a larger dataset.")


with tab4:
    st.header("Filtered Data")
    st.dataframe(filtered_df)

    csv_buffer = BytesIO()
    filtered_df.to_csv(csv_buffer, index=False)
    st.download_button(
        label="Download Cleaned CSV",
        data=csv_buffer.getvalue(),
        file_name="cleaned_sales_data.csv",
        mime="text/csv"
    )
