import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Membaca file CSV
df = pd.read_csv("transaksi.csv")

# Menampilkan jumlah missing value
print("Missing Value Revenue:")
print(df["Revenue"].isnull().sum())

# Mengisi missing value dengan rata-rata
mean_revenue = df["Revenue"].mean()
df["Revenue"] = df["Revenue"].fillna(mean_revenue)

# Mengelompokkan total penjualan berdasarkan kategori produk
penjualan_kategori = df.groupby("Kategori Produk")["Revenue"].sum()

print("\nTotal Penjualan per Kategori:")
print(penjualan_kategori)

# Mengubah hasil grouping menjadi array NumPy
sales_array = penjualan_kategori.to_numpy()

# Menghitung statistik
print("\nMedian:", np.median(sales_array))
print("Standar Deviasi:", np.std(sales_array))

# Membuat grafik batang
plt.figure(figsize=(6,4))
plt.bar(penjualan_kategori.index, penjualan_kategori.values)
plt.xlabel("Kategori Produk")
plt.ylabel("Total Penjualan")
plt.title("Total Penjualan per Kategori Produk")
plt.show()