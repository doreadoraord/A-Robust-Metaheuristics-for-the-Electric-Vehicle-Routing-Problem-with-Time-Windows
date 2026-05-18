import os
import time as timer
import pandas as pd
import numpy as np
from numba import njit

# ==========================================
# 1. KISITLARA SIKI SIKIYA BAĞLI ROTA ÇÖZÜCÜ (DECODER)
# (Makaledeki Constraint-Strict Route Simulator)
# ==========================================
@njit
def eval_chromosome(chromosome, dist_matrix, demand, early, late, service, stations, depot, V, C, Q, h, g, PENALTY, PENALTY_LATE):
    total_dist = 0.0
    time = 0.0
    load = 0.0
    battery = Q
    curr = depot
    vehicles = 1

    for i in range(len(chromosome)):
        cust = chromosome[i]
        dem = demand[cust]
        tw_early = early[cust]
        tw_late = late[cust]
        srv = service[cust]

        if load + dem <= C:
            d_direct = dist_matrix[curr, cust]
            t_direct = d_direct / V
            e_direct = d_direct * h

            min_e_to_depot = dist_matrix[cust, depot] * h
            for s_idx in range(len(stations)):
                st = stations[s_idx]
                e_c_s = dist_matrix[cust, st] * h
                if e_c_s < min_e_to_depot:
                    min_e_to_depot = e_c_s

            arr_direct = time + t_direct
            can_direct = False
            if battery >= (e_direct + min_e_to_depot) - 1e-4 and arr_direct <= tw_late + 1e-4:
                can_direct = True

            can_via_st = False
            best_arr_via = 99999999.0
            best_d1, best_d2 = 0.0, 0.0

            if not can_direct:
                for s_idx in range(len(stations)):
                    st = stations[s_idx]
                    d1 = dist_matrix[curr, st]
                    e1 = d1 * h
                    if battery >= e1 - 1e-4:
                        arr_st = time + (d1 / V)
                        charge_t = (Q - (battery - e1)) * g
                        leave_st = arr_st + charge_t
                        d2 = dist_matrix[st, cust]
                        e2 = d2 * h

                        if Q >= (e2 + min_e_to_depot) - 1e-4:
                            arr_cust = leave_st + (d2 / V)
                            if arr_cust <= tw_late + 1e-4:
                                start_srv = arr_cust if arr_cust > tw_early else tw_early
                                if start_srv < best_arr_via:
                                    best_arr_via = start_srv
                                    can_via_st = True
                                    best_d1, best_d2 = d1, d2

            if can_direct:
                time = (arr_direct if arr_direct > tw_early else tw_early) + srv
                battery -= e_direct
                load += dem
                total_dist += d_direct
                curr = cust
                continue
            elif can_via_st:
                time = best_arr_via + srv
                battery = Q - (best_d2 * h)
                load += dem
                total_dist += (best_d1 + best_d2)
                curr = cust
                continue

        # Aracı Kapat ve Depoya Dön
        d_depot = dist_matrix[curr, depot]
        if battery >= (d_depot * h) - 1e-4:
            total_dist += d_depot
        else:
            has_st = False
            best_d_added = 999999.0
            for s_idx in range(len(stations)):
                st = stations[s_idx]
                d1 = dist_matrix[curr, st]
                if battery >= (d1 * h) - 1e-4:
                    d2 = dist_matrix[st, depot]
                    if d1 + d2 < best_d_added:
                        best_d_added = d1 + d2
                        has_st = True
            if has_st: total_dist += best_d_added
            else: total_dist += PENALTY_LATE

        # Yeni Araç Çıkar
        vehicles += 1
        time, load, battery, curr = 0.0, 0.0, Q, depot

        # Kalan Müşteriyi Yeni Araca Ekle
        d_direct = dist_matrix[curr, cust]
        t_direct = d_direct / V
        e_direct = d_direct * h

        min_e_to_depot = dist_matrix[cust, depot] * h
        for s_idx in range(len(stations)):
            st = stations[s_idx]
            e_c_s = dist_matrix[cust, st] * h
            if e_c_s < min_e_to_depot: min_e_to_depot = e_c_s

        arr_direct = time + t_direct
        if battery >= (e_direct + min_e_to_depot) - 1e-4 and arr_direct <= tw_late + 1e-4:
            time = (arr_direct if arr_direct > tw_early else tw_early) + srv
            battery -= e_direct
            load += dem
            total_dist += d_direct
            curr = cust
        else:
            total_dist += PENALTY_LATE
            time = (arr_direct if arr_direct > tw_early else tw_early) + srv
            battery -= e_direct
            load += dem
            curr = cust

    # Son Aracı Depoya Döndür
    if curr != depot:
        d_depot = dist_matrix[curr, depot]
        if battery >= (d_depot * h) - 1e-4: total_dist += d_depot
        else:
            has_st = False
            best_d_added = 999999.0
            for s_idx in range(len(stations)):
                st = stations[s_idx]
                d1 = dist_matrix[curr, st]
                if battery >= (d1 * h) - 1e-4:
                    d2 = dist_matrix[st, depot]
                    if d1 + d2 < best_d_added:
                        best_d_added = d1 + d2
                        has_st = True
            if has_st: total_dist += best_d_added
            else: total_dist += PENALTY_LATE

    fitness = (vehicles * PENALTY) + total_dist
    return fitness, total_dist, vehicles

# ==========================================
# 2. GENETİK OPERATÖRLER (C-SPEED)
# ==========================================
@njit
def order_crossover(p1, p2):
    size = len(p1)
    offspring = np.full(size, -1, dtype=np.int32)
    
    # Alt kümeyi (swath) seç
    idx1 = np.random.randint(0, size - 1)
    idx2 = np.random.randint(idx1 + 1, size)
    
    # Ebeveyn 1'den swath'ı kopyala
    for i in range(idx1, idx2):
        offspring[i] = p1[i]
        
    # Kalan boşlukları Ebeveyn 2'den sırayla doldur
    p2_idx = 0
    off_idx = 0
    while off_idx < size:
        if idx1 <= off_idx < idx2:
            off_idx += 1
            continue
            
        val = p2[p2_idx]
        # P2'deki gen Offspring'de var mı diye kontrol et (Kopya Engelleme)
        is_in_swath = False
        for k in range(idx1, idx2):
            if p1[k] == val:
                is_in_swath = True
                break
                
        if not is_in_swath:
            offspring[off_idx] = val
            off_idx += 1
        p2_idx += 1
        
    return offspring

@njit
def swap_mutation(chromosome):
    size = len(chromosome)
    idx1 = np.random.randint(0, size)
    idx2 = np.random.randint(0, size)
    temp = chromosome[idx1]
    chromosome[idx1] = chromosome[idx2]
    chromosome[idx2] = temp
    return chromosome

# ==========================================
# 3. GENETİK ALGORİTMA ANA MOTORU (EVRİM DÖNGÜSÜ)
# ==========================================
@njit
def run_numba_ga(initial_population, dist_matrix, demand, early, late, service, stations, depot,
                 V, C, Q, h, g, PENALTY, PENALTY_LATE, pop_size, max_gen, mutation_rate):
    
    N_cust = initial_population.shape[1]
    population = initial_population.copy()
    fitness_scores = np.zeros(pop_size, dtype=np.float64)
    distances = np.zeros(pop_size, dtype=np.float64)
    vehicles = np.zeros(pop_size, dtype=np.int32)
    
    best_chrom = np.zeros(N_cust, dtype=np.int32)
    best_fit = 999999999.0
    best_dist = 999999999.0
    best_veh = 9999
    
    elitism_count = int(pop_size * 0.20) # Top %20 korunur
    
    for gen in range(max_gen):
        # Tüm popülasyonun Fitness'ını hesapla
        for i in range(pop_size):
            fit, dist, veh = eval_chromosome(population[i], dist_matrix, demand, early, late, service, stations, depot, V, C, Q, h, g, PENALTY, PENALTY_LATE)
            fitness_scores[i] = fit
            distances[i] = dist
            vehicles[i] = veh
            
            if fit < best_fit:
                best_fit = fit
                best_dist = dist
                best_veh = veh
                for k in range(N_cust): best_chrom[k] = population[i, k]
                
        # Popülasyonu fitness'a göre sırala (Turnuva için)
        sort_indices = np.argsort(fitness_scores)
        
        next_population = np.zeros((pop_size, N_cust), dtype=np.int32)
        
        # 1. Adım: Elitizm (En iyileri doğrudan yeni nesle aktar)
        for i in range(elitism_count):
            elite_idx = sort_indices[i]
            for k in range(N_cust): next_population[i, k] = population[elite_idx, k]
            
        # 2. Adım: Crossover & Mutation
        for i in range(elitism_count, pop_size):
            # Turnuva Seçilimi (Rastgele 3 adaydan en iyisini seç)
            t1_a, t1_b, t1_c = np.random.randint(0, pop_size), np.random.randint(0, pop_size), np.random.randint(0, pop_size)
            parent1_idx = t1_a if fitness_scores[t1_a] < fitness_scores[t1_b] and fitness_scores[t1_a] < fitness_scores[t1_c] else (t1_b if fitness_scores[t1_b] < fitness_scores[t1_c] else t1_c)
            
            t2_a, t2_b, t2_c = np.random.randint(0, pop_size), np.random.randint(0, pop_size), np.random.randint(0, pop_size)
            parent2_idx = t2_a if fitness_scores[t2_a] < fitness_scores[t2_b] and fitness_scores[t2_a] < fitness_scores[t2_c] else (t2_b if fitness_scores[t2_b] < fitness_scores[t2_c] else t2_c)
            
            p1 = population[parent1_idx]
            p2 = population[parent2_idx]
            
            offspring = order_crossover(p1, p2)
            
            if np.random.rand() < mutation_rate:
                offspring = swap_mutation(offspring)
                
            for k in range(N_cust): next_population[i, k] = offspring[k]
            
        population = next_population.copy()
        
    return best_chrom, best_dist, best_veh

def main():
    KLASOR_YOLU = r"C:\Users\BORAN DORA\Desktop\Sonbitirme" 
    SECILEN_VERI = "ESOGU_RC60_TW1.txt"  # GA TESTİ İÇİN
    MESAFE_VERISI = "NewDistanceMatrix.xlsx"  
    
    print("--- EVRPTW COZUMU BASLATILIYOR (V22 QUANTUM-GA | GENETIC ALGORITHM) ---") 
    
    MESAFE_DOSYASI_YOLU = os.path.join(KLASOR_YOLU, MESAFE_VERISI) 
    VERI_DOSYASI_YOLU = os.path.join(KLASOR_YOLU, SECILEN_VERI) 
                
    if not os.path.exists(MESAFE_DOSYASI_YOLU): 
        print(f"HATA: '{MESAFE_VERISI}' bulunamadi!") 
        return 
        
    np.random.seed(42)
    harita_kodu = SECILEN_VERI.split('_')[1] 
    is_clustered = harita_kodu.startswith('C')

    df_dist = pd.read_excel(MESAFE_DOSYASI_YOLU) 
    df_dist.set_index(df_dist.columns[0], inplace=True) 
    df_dist.columns = [str(c).strip().replace('.0','') for c in df_dist.columns] 
    df_dist.index = [str(i).strip().replace('.0','') for i in df_dist.index] 
            
    V_SPD, C_CAP, Q_BATT, H_DIS, G_CHG = 12.5, 350.0, 3000.0, 1.0, 0.18
    
    raw_nodes = {}
    with open(VERI_DOSYASI_YOLU, "r", encoding='utf-8', errors='ignore') as f: 
        for line in f.readlines(): 
            parts = line.strip().split() 
            if not parts or parts[0].startswith("ID"): continue 
            if len(parts) >= 8 and parts[1] in ["d", "c", "cs"]: 
                raw_nodes[parts[0].strip()] = { 
                    "type": parts[1].strip(), "demand": float(parts[4]), 
                    "serviceTime": float(parts[5]), "earliest": float(parts[6]), "latest": float(parts[7]) 
                } 
            
    depot_node_id = [n for n, d in raw_nodes.items() if d["type"] == "d"][0] 
    customer_nodes_id = [n for n, d in raw_nodes.items() if d["type"] == "c"] 
    station_nodes_id = [n for n, d in raw_nodes.items() if d["type"] in ["cs", "d"]] 
    
    alias_map = {}
    for node in raw_nodes.keys():
        if node not in df_dist.index:
            alt = node[:-2] + "/1" if node.endswith("/2") else node[:-2] + "/2" if node.endswith("/1") else node.replace("1", "2") if "1" in node else node.replace("2", "1")
            if alt in df_dist.index: alias_map[node] = alt

    all_nodes = list(raw_nodes.keys())
    N = len(all_nodes)
    node_to_idx = {node: idx for idx, node in enumerate(all_nodes)}
    
    dist_matrix_np = np.zeros((N, N), dtype=np.float64)
    demand_np = np.zeros(N, dtype=np.float64)
    early_np = np.zeros(N, dtype=np.float64)
    late_np = np.zeros(N, dtype=np.float64)
    service_np = np.zeros(N, dtype=np.float64)

    for i in range(N):
        u_str = all_nodes[i]
        u_alias = alias_map.get(u_str, u_str)
        demand_np[i] = raw_nodes[u_str]["demand"]
        early_np[i] = raw_nodes[u_str]["earliest"]
        late_np[i] = raw_nodes[u_str]["latest"]
        service_np[i] = raw_nodes[u_str]["serviceTime"]
        for j in range(N):
            v_str = all_nodes[j]
            v_alias = alias_map.get(v_str, v_str)
            try:
                val = df_dist.loc[u_alias, v_alias]
                dist_matrix_np[i][j] = round(float(val.iloc[0, 0]) if isinstance(val, pd.DataFrame) else float(val.iloc[0]) if isinstance(val, pd.Series) else float(val))
            except: dist_matrix_np[i][j] = 999999.0

    depot_idx = node_to_idx[depot_node_id]
    st_indices = np.array([node_to_idx[n] for n in station_nodes_id], dtype=np.int32)
    cust_indices = np.array([node_to_idx[n] for n in customer_nodes_id], dtype=np.int32)

    # ==========================================
    # GA HİPERPARAMETRELERİ (Makale Tablo 4'e Göre)
    # ==========================================
    num_cust = len(cust_indices)
    if num_cust <= 10:
        POP_SIZE, MAX_GEN, MUTATION_RATE = 100, 300, 0.40
    elif num_cust <= 30:
        POP_SIZE, MAX_GEN, MUTATION_RATE = 150, 500, 0.40
    else:
        POP_SIZE, MAX_GEN, MUTATION_RATE = 200, 800, 0.40

    # Popülasyon Başlatma (Random Permutasyon Havuzu)
    initial_pop = np.zeros((POP_SIZE, num_cust), dtype=np.int32)
    for i in range(POP_SIZE):
        shuffled = cust_indices.copy()
        np.random.shuffle(shuffled)
        initial_pop[i] = shuffled

    print(f"-> Popülasyon Boyutu: {POP_SIZE} | Nesil (Jenerasyon): {MAX_GEN} | Makine Kodu Derleniyor...")
    PENALTY_VEHICLE = 10000.0 if is_clustered else 5000.0
    PENALTY_LATE = 999999.0
    
    # Isınma Turu
    _ = run_numba_ga(initial_pop[:2], dist_matrix_np, demand_np, early_np, late_np, service_np, st_indices, depot_idx, V_SPD, C_CAP, Q_BATT, H_DIS, G_CHG, PENALTY_VEHICLE, PENALTY_LATE, 2, 1, 0.1)
    
    print("-> Derleme Tamamlandı! Evrimsel Döngü (OX Crossover) Başlıyor...")
    start_time = timer.time() 
    
    best_chrom, best_dist, best_veh = run_numba_ga(
        initial_pop, dist_matrix_np, demand_np, early_np, late_np, service_np, st_indices, depot_idx,
        V_SPD, C_CAP, Q_BATT, H_DIS, G_CHG, PENALTY_VEHICLE, PENALTY_LATE,
        POP_SIZE, MAX_GEN, MUTATION_RATE
    )
                
    end_time = timer.time() 
    gercek_mesafe = best_dist - (int(best_dist // 999999.0) * 999999.0)
    
    print("\n==========================================") 
    print(f"🏁 GA EVRİMİ TAMAMLANDI! (Sure: {end_time - start_time:.4f} sn)") 
    print(f"-> Harita: {SECILEN_VERI}")
    print(f"-> Kullanilan Arac Sayisi: {best_veh}") 
    print(f"-> Toplam Kat Edilen Gercek Mesafe: {gercek_mesafe:.2f} Metre") 
    print("==========================================") 

if __name__ == "__main__": 
    main()