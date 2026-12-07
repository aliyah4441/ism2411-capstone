# ISM2411 Capstone — Shipping & Delivery Analysis
# Author: Aliyah
# Date: December 6, 2026

# Business Questions:
# 1. What is the difference between the best-performing carrier on-time delivery and the average of all carriers?
# 2. What is the cheapest combination? What effect do shipment size and choice of carrier have on freight rates?
# 3. Which warehouse experiences the most delivery delays and what impact does it have on its operating effectiveness?
# Ai disclosure: Used to check quality of question and helped by giving suggestions on how to reframe questions to make it more understandable.

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 1. LOAD
df = pd.read_csv("data/capstone_shipments.csv")

print("Raw shape:", df.shape)
print(df.head())
df.info()
print(df.isnull().sum())
print(df.describe())

# 2. CLEAN

# Standardize column names
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

# Inspect standardized columns
print(df.columns.tolist())

# Remove exact duplicate rows
df = df.drop_duplicates()

# Check remaining missing values
print(df.isnull().sum())

# Check numerical values
print(df.describe())

# Inspect text columns for typos and inconsistent values
for col in df.select_dtypes(include="object").columns:
    print("\nColumn:", col)
    print(df[col].value_counts().head(15))

# Check missing values
print(df.isnull().sum())

# Fix the dates so they all follow the same format
df["ship_date"] = pd.to_datetime(
    df["ship_date"], format="mixed", errors="coerce"
)

# Remove dollar signs and commas so I can calculate costs
for col in ["order_value", "freight_cost"]:
    df[col] = pd.to_numeric(
        df[col].str.replace("$", "", regex=False)
               .str.replace(",", "", regex=False),
        errors="coerce"
    )

# Make carrier names consistent
df["carrier"] = df["carrier"].str.strip().str.title()

# Fix spelling and spacing mistakes in carrier names
df["carrier"] = df["carrier"].replace({
    "Costal Express": "Coastal Express",
    "Gulf  Parcel": "Gulf Parcel"
})

# Check for unrealistic shipment quantities
print(df[df["units"] == 9999])
print(df[df["units"] == 0])

# Check shipments with negative freight costs
print(df[df["freight_cost"] < 0])

# Check what information is still missing
print(df.isnull().sum())

print("Current shape:", df.shape)
print(df.describe())
print(df["carrier"].value_counts())

# Label missing warehouses instead of guessing their location
df["warehouse"] = df["warehouse"].fillna("Unknown")

# Remove shipments without a valid shipping date
df = df.dropna(subset=["ship_date"])

# Remove unrealistic quantities
df = df[(df["units"] > 0) & (df["units"] != 9999)]

# Remove duplicate records after standardizing the data
df = df.drop_duplicates()

print("Clean shape:", df.shape)

# 3. DERIVED COLUMNS

# Calculate the difference between actual and promised delivery days
df["delay_days"] = df["actual_days"] - df["promised_days"]

# Identify shipments that arrived on time
df["on_time"] = (df["delay_days"] <= 0).where(
    df["actual_days"].notna()
)

# Calculate shipping cost for each unit
df["cost_per_unit"] = df["freight_cost"] / df["units"]

# Extract the month from each shipping date
df["month"] = df["ship_date"].dt.month

# 4. DESCRIPTIVE SUMMARY

# Get an overview of the cleaned shipping data
print("\nDescriptive Statistics:")
print(df.describe())

# Check how many shipments each carrier handled
print("\nShipments by Carrier:")
print(df["carrier"].value_counts())

# Check how many shipments each warehouse handled
print("\nShipments by Warehouse:")
print(df["warehouse"].value_counts())

# 5. BUSINESS QUESTION 1

# Calculate the on-time delivery percentage for each carrier
carrier_rates = df.groupby("carrier")["on_time"].mean() * 100

# Calculate the overall on-time delivery percentage
overall_rate = df["on_time"].mean() * 100

# Display the results
print("\nOn-time delivery rates:")
print(carrier_rates.sort_values(ascending=False))

print("\nOverall on-time delivery rate:")
print(overall_rate)

# Create a bar chart to compare carrier performance
carrier_rates.sort_values(ascending=False).plot(kind="bar")

plt.axhline(overall_rate, color="red", linestyle="--",
            label="Overall Average")

plt.title("On-Time Delivery Rate by Carrier")
plt.xlabel("Carrier")
plt.ylabel("On-Time Delivery Rate (%)")
plt.xticks(rotation=45)
plt.legend()
plt.tight_layout()

# Save the chart before displaying it
plt.savefig("charts/carrier_performance.png",
            dpi=150, bbox_inches="tight")
plt.show()

# 6. BUSINESS QUESTION 2

# Separate shipments into groups based on the number of units
df["shipment_size"] = pd.cut(
    df["units"],
    bins=[0, 50, 100, float("inf")],
    labels=["Small", "Medium", "Large"]
)

# Compare the average shipping cost per unit
shipping_costs = df.groupby(
    ["carrier", "shipment_size"], observed=True
)["cost_per_unit"].mean().unstack()

print("\nAverage Freight Cost per Unit:")
print(shipping_costs)

# Compare shipping costs by carrier and shipment size
shipping_costs.plot(kind="bar", figsize=(10, 6))

plt.title("Average Freight Cost per Unit by Carrier and Shipment Size")
plt.xlabel("Carrier")
plt.ylabel("Average Cost per Unit ($)")
plt.xticks(rotation=45)
plt.legend(title="Shipment Size")
plt.tight_layout()

# Save the chart
plt.savefig("charts/shipping_expenses.png",
            dpi=150, bbox_inches="tight")
plt.show()

# 7. BUSINESS QUESTION 3

# Identify shipments that arrived later than promised
df["late"] = (df["delay_days"] > 0).where(
    df["actual_days"].notna()
)

# Only compare shipments with a known warehouse
warehouse_data = df[df["warehouse"] != "Unknown"]

# Calculate the percentage of late shipments at each warehouse
warehouse_delays = warehouse_data.groupby(
    "warehouse"
)["late"].mean().astype(float) * 100

# Calculate the average length of delays for late shipments
average_delays = warehouse_data[
    warehouse_data["delay_days"] > 0
].groupby("warehouse")["delay_days"].mean()

print("\nLate Delivery Rate by Warehouse:")
print(warehouse_delays.sort_values(ascending=False))

print("\nAverage Length of Delivery Delays:")
print(average_delays)

# Create a chart comparing warehouse delay rates
warehouse_delays.sort_values(ascending=False).plot(
    kind="bar", color="orange"
)

plt.title("Late Delivery Rate by Warehouse")
plt.xlabel("Warehouse")
plt.ylabel("Late Deliveries (%)")
plt.xticks(rotation=0)
plt.tight_layout()

# Save the chart
plt.savefig("charts/warehouse_efficiency.png",
            dpi=150, bbox_inches="tight")
plt.close()

# 8. SAVE CLEAN DATA

# Save the cleaned data so it can be used again
df.to_csv("data/clean_data.csv", index=False)

print("\nCapstone complete!")
print("Clean data saved to data/clean_data.csv")