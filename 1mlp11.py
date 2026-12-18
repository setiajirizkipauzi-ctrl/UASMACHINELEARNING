import pandas as pd

class Transaksi:
    def __init__(self, pelanggan, kategori, revenue):
        self.pelanggan = pelanggan
        self.kategori = kategori
        self.revenue = revenue

    def tampilkan(self):
        return f"{self.pelanggan} - {self.kategori} - {self.revenue}"

# Baca CSV
df = pd.read_csv("transaksi.csv")

# Buat object dari setiap baris CSV
data_transaksi = []

for _, row in df.iterrows():
    transaksi = Transaksi(
        row["ID_Pelanggan"],
        row["Kategori Produk"],
        row["Revenue"]
    )
    data_transaksi.append(transaksi)

# Tampilkan data
for t in data_transaksi:
    print(t.tampilkan())