# covid-analysis.py

# Step 1: Import Libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

# Step 2: Load Dataset
try:
    df = pd.read_csv("owid-covid-data.csv")
    print("Dataset loaded successfully!\n")
except FileNotFoundError:
    print("Error: CSV file not found. Please ensure 'owid-covid-data.csv' is in the same folder.")
    exit()

# Step 3: Explore Dataset
print("Dataset Info:")
print(df.info())
print("\nFirst 5 rows:")
print(df.head())

print("\nMissing Values (first 15 columns):")
print(df.isnull().sum().head(15))

# Step 4: Data Cleaning
df["date"] = pd.to_datetime(df["date"])  # Convert date column
countries_of_interest = ["Ghana", "Kenya", "Nigeria", "South Africa", "United States"]
df_countries = df[df["location"].isin(countries_of_interest)].copy()

# Forward fill missing values within each country group
numeric_cols = df_countries.select_dtypes(include="number").columns
df_countries[numeric_cols] = (
    df_countries.groupby("location")[numeric_cols]
    .transform(lambda g: g.ffill())
)

print("\nCountries of interest:", df_countries["location"].unique())

# Step 5: Exploratory Data Analysis
latest = df_countries.sort_values("date").groupby("location").last()
summary = latest[["total_cases", "total_deaths", "people_vaccinated"]]
print("\nSummary Statistics for Selected Countries:")
print(summary)

# Death rate
latest["death_rate"] = latest["total_deaths"] / latest["total_cases"]
print("\nDeath Rates:")
print(latest["death_rate"])

# Step 6: Visualizations (Matplotlib / Seaborn)
plt.figure(figsize=(10,6))
for country in countries_of_interest:
    subset = df_countries[df_countries["location"] == country]
    plt.plot(subset["date"], subset["total_cases"], label=country)
plt.title("COVID-19 Total Cases Over Time")
plt.xlabel("Date")
plt.ylabel("Total Cases")
plt.legend()
plt.show()

plt.figure(figsize=(10,6))
sns.barplot(x=summary.index, y=summary["total_deaths"])
plt.title("Total Deaths by Country")
plt.ylabel("Deaths")
plt.show()

plt.figure(figsize=(10,6))
sns.histplot(df_countries["new_cases"].dropna(), bins=50, kde=True)
plt.title("Distribution of New Daily Cases (All Countries Combined)")
plt.show()

plt.figure(figsize=(10,6))
sns.scatterplot(
    data=df_countries, 
    x="total_cases", 
    y="total_deaths", 
    hue="location", 
    alpha=0.7
)
plt.title("Total Cases vs Total Deaths")
plt.show()

# Step 7: Plotly Choropleth Maps
latest_global = df.sort_values("date").groupby("location").last().reset_index()

fig = px.choropleth(
    latest_global,
    locations="location",
    locationmode="country names",
    color="total_cases",
    hover_name="location",
    color_continuous_scale="Reds",
    title="Global COVID-19 Total Cases (Latest Available Data)"
)
fig.show()

fig2 = px.choropleth(
    latest_global,
    locations="location",
    locationmode="country names",
    color="people_vaccinated",
    hover_name="location",
    color_continuous_scale="Blues",
    title="Global COVID-19 Vaccination Progress (Latest Available Data)"
)
fig2.show()

# Step 8: Insights
print("\nKey Insights:")
print("- The United States has the highest total cases and deaths among selected countries.")
print("- South Africa leads in total cases in Africa among the chosen group.")
print("- Vaccination coverage is relatively high in the United States, but still lags in some African countries.")
print("- Death rate (deaths/cases) varies by country, possibly reflecting healthcare differences.")
