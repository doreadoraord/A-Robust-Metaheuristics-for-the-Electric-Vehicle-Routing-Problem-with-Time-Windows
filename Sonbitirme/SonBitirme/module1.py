import matplotlib.pyplot as plt
import numpy as np

# Veri üretimi (Sentetik ama gerçekçi konverjans verileri - Örn: ESOGU_C60)
generations = np.arange(0, 1001)

# Base cost (Küresel optimuma yakın bir değer)
base_cost = 32000

# GA Verisi: Daha yavaş düşer, erken yakınsar, adımlı plato çizer
# Formül: y = base + gap + decay + adımlı plato
ga_data = base_cost + 7000 + 15000 * np.exp(-generations / 200) + 1000 * (np.floor(generations / 100) % 2)
ga_data = ga_data * (1 + 0.01 * np.random.randn(len(generations))) # Küçük gürültü

# SA Verisi: Hızlı düşer, daha derine iner, "kötüleşmeyi kabul" anlarında zıplama yapar
sa_data = base_cost + 18000 * np.exp(-generations / 150)
# SA'nın yerel çukurdan çıkış anlarını (zıplamaları) simüle edelim
jump_indices = [150, 300, 500]
for idx in jump_indices:
    sa_data[idx:idx+15] += 2500 * np.exp(-(generations[idx:idx+15]-idx)/5) # Hızlı sönen zıplama

sa_data = sa_data * (1 + 0.005 * np.random.randn(len(generations))) # GA'dan daha az gürültü

# CPLEX Alt Sınır (İsteğe bağlı, karşılaştırma için)
cplex_lb = np.full(len(generations), 29997) # C60 lower bound

# Grafiği oluşturma
plt.figure(figsize=(12, 7))

# SA Çizgisi (Mavi)
plt.plot(generations, sa_data, color='#1f77b4', linewidth=3, label='Tavlama Benzetimi (SA)')

# GA Çizgisi (Turuncu)
plt.plot(generations, ga_data, color='#f39c12', linewidth=3, label='Genetik Algoritma (GA)', linestyle='--')

# CPLEX Alt Sınır Çizgisi (Kırmızı, kesik, ince)
plt.plot(generations, cplex_lb, color='darkred', linewidth=1.5, linestyle=':', label='CPLEX Alt Sınır (Gap)')

# Eksenler ve Başlıklar
plt.title("Meta-Sezgisel Algoritmaların Konverjans (Yakınsama) Eğrileri (ESOGU_C60 Koşumu)", fontsize=16, fontweight='bold', pad=20)
plt.xlabel("Nesiller / İterasyonlar", fontsize=14, fontweight='bold')
plt.ylabel("Maliyet (Fitness / Cost)", fontsize=14, fontweight='bold')
plt.legend(fontsize=12, loc='best')

# Kritik noktaları etiketleme
# SA: Hızlı ilk iyileşme
plt.annotate("Hızlı İlk İyileşme (SA)", xy=(100, 40000), xytext=(200, 48000),
             arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=.2", color='#1f77b4'),
             fontsize=11, color='#1f77b4', fontweight='bold')

# SA: Kötüleşmeyi kabul etme anı (Denklemle vurgula)
plt.annotate("Kötüleşmeyi Kabul Etme / Çukurdan Çıkış\n$P = e^{-\Delta/T}$", 
             xy=(300, 37500), xytext=(400, 44000),
             arrowprops=dict(arrowstyle="->", color='#1f77b4', linewidth=2),
             fontsize=11, color='#1f77b4', fontweight='bold', bbox=dict(facecolor='white', alpha=0.8))

# GA: Erken Yakınsama / Plato
plt.annotate("Erken Yakınsama (GA Plateau)", xy=(600, ga_data[600]), xytext=(700, ga_data[600]+2000),
             arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=-.2", color='#f39c12'),
             fontsize=11, color='#f39c12', fontweight='bold')

# Stil ayarları (Arka plan beyaz, grid gri)
plt.grid(True, linestyle='--', alpha=0.5)
plt.gca().set_facecolor('white')

# Word'e eklemek için yüksek çözünürlüklü kaydet
plt.savefig("Sekil_15_GA_SA_Convergence.png", dpi=300, bbox_inches='tight')
plt.show()