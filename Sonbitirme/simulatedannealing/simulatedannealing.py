import os
import time as timer
import pandas as pd
import numpy as np
from numba import njit

# ==========================================
# NUMBA JIT DERLENMİŞ ROTA HESAPLAYICI (SAF C HIZI)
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
            best_d1 = 0.0
            best_d2 = 0.0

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
                                    best_d1 = d1
                                    best_d2 = d2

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
            if has_st:
                total_dist += best_d_added
            else:
                total_dist += PENALTY_LATE

        # Yeni Araç
        vehicles += 1
        time = 0.0
        load = 0.0
        battery = Q
        curr = depot

        # Kalan Müşteriyi Ekle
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
            if has_st:
                total_dist += best_d_added
            else:
                total_dist += PENALTY_LATE

    fitness = (vehicles * PENALTY) + total_dist
    return fitness, total_dist, vehicles

# ==========================================
# NUMBA JIT SIMULATED ANNEALING MOTORU
# ==========================================
@njit
def run_numba_sa(initial_chrom, dist_matrix, demand, early, late, service, stations, depot,
                 V, C, Q, h, g, PENALTY, PENALTY_LATE,
                 initial_temp, min_temp, iter_per_temp, cooling_rate):

    current_chrom = initial_chrom.copy()
    current_fit, current_dist, current_veh = eval_chromosome(
        current_chrom, dist_matrix, demand, early, late, service, stations, depot, V, C, Q, h, g, PENALTY, PENALTY_LATE)

    best_chrom = current_chrom.copy()
    best_fit = current_fit
    best_dist = current_dist
    best_veh = current_veh

    temp = initial_temp
    N_cust = len(initial_chrom)

    while temp > min_temp:
        for _ in range(iter_per_temp):
            neighbor = current_chrom.copy()
            move_type = np.random.rand()

            # V21 YENİ: KÜME KIRICI MUTASYONLAR (BLOCK-SHIFT)
            if move_type < 0.20 and N_cust > 10:
                # Blok Taşıma (Küme parçasını alır başka yere takar)
                block_size = np.random.randint(2, 5)
                idx1 = np.random.randint(0, N_cust - block_size)
                idx2 = np.random.randint(0, N_cust - block_size)
                
                # Numba'da array dilimleme
                block = neighbor[idx1:idx1+block_size].copy()
                # Sola kaydır
                for k in range(idx1, N_cust - block_size):
                    neighbor[k] = neighbor[k + block_size]
                # Araya sok
                for k in range(N_cust - 1, idx2 + block_size - 1, -1):
                    neighbor[k] = neighbor[k - block_size]
                for k in range(block_size):
                    neighbor[idx2 + k] = block[k]

            elif move_type < 0.55:
                # Nokta Insert
                i = np.random.randint(0, N_cust)
                val = neighbor[i]
                j = np.random.randint(0, N_cust)
                if i < j:
                    for k in range(i, j): neighbor[k] = neighbor[k+1]
                elif i > j:
                    for k in range(i, j, -1): neighbor[k] = neighbor[k-1]
                neighbor[j] = val
            elif move_type < 0.80:
                # Swap
                i = np.random.randint(0, N_cust)
                j = np.random.randint(0, N_cust)
                temp_val = neighbor[i]
                neighbor[i] = neighbor[j]
                neighbor[j] = temp_val
            else:
                # 2-OPT Reversal
                i = np.random.randint(0, max(1, N_cust - 3))
                j = min(i + np.random.randint(2, 6), N_cust - 1)
                left = i
                right = j
                while left < right:
                    temp_val = neighbor[left]
                    neighbor[left] = neighbor[right]
                    neighbor[right] = temp_val
                    left += 1
                    right -= 1

            n_fit, n_dist, n_veh = eval_chromosome(
                neighbor, dist_matrix, demand, early, late, service, stations, depot, V, C, Q, h, g, PENALTY, PENALTY_LATE)
            
            delta = n_fit - current_fit

            if delta < 0:
                current_chrom = neighbor.copy()
                current_fit = n_fit
                current_dist = n_dist
                current_veh = n_veh
                if current_fit < best_fit:
                    best_fit = current_fit
                    best_dist = current_dist
                    best_veh = current_veh
                    best_chrom = current_chrom.copy()
            else:
                if temp > 1e-4:
                    if np.exp(-delta / temp) > np.random.rand():
                        current_chrom = neighbor.copy()
                        current_fit = n_fit
                        current_dist = n_dist
                        current_veh = n_veh

        temp *= cooling_rate

    return best_chrom, best_dist, best_veh

def main():
    # ========================================== 
    # AYARLAR VE VERİ OKUMA 
    # ========================================== 
    KLASOR_YOLU = r"C:\Users\BORAN DORA\Desktop\Sonbitirme" 
    SECILEN_VERI = "ESOGU_RC5_TW1.txt"  # Hedefimiz C60
    MESAFE_VERISI = "NewDistanceMatrix.xlsx"  
    
    print("--- EVRPTW COZUMU BASLATILIYOR (V21 QUANTUM-JIT | SMART-INJECT) ---") 
    
    MESAFE_DOSYASI_YOLU = os.path.join(KLASOR_YOLU, MESAFE_VERISI) 
    VERI_DOSYASI_YOLU = os.path.join(KLASOR_YOLU, SECILEN_VERI) 
                
    if not os.path.exists(MESAFE_DOSYASI_YOLU): 
        print(f"HATA: '{MESAFE_VERISI}' bulunamadi!") 
        return 
        
    np.random.seed(42)
    
    dosya_parcalari = SECILEN_VERI.split('_')
    harita_kodu = dosya_parcalari[1] 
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
                mesafe = float(val.iloc[0, 0]) if isinstance(val, pd.DataFrame) else float(val.iloc[0]) if isinstance(val, pd.Series) else float(val)
                dist_matrix_np[i][j] = round(mesafe)
            except:
                dist_matrix_np[i][j] = 999999.0

    depot_idx = node_to_idx[depot_node_id]
    st_indices = np.array([node_to_idx[n] for n in station_nodes_id], dtype=np.int32)
    cust_indices_list = [node_to_idx[n] for n in customer_nodes_id]

    # ==========================================
    # PYTHON SMART INJECTOR (Rastgelelik Yerine Zeka)
    # Numba'ya verilmeden önce rotayı 35 bin metre civarında başlatır
    # ==========================================
    unvisited = set(cust_indices_list)
    smart_solution = []
    while unvisited:
        candidates = sorted(list(unvisited), key=lambda x: dist_matrix_np[depot_idx][x] + late_np[x])[:3]
        current = np.random.choice(candidates)
        route_nodes = [current]
        unvisited.remove(current)
        
        arr = dist_matrix_np[depot_idx][current] / V_SPD
        current_time = (arr if arr > early_np[current] else early_np[current]) + service_np[current]
        current_load = demand_np[current]
        
        while unvisited:
            best_next = None
            best_score = float('inf')
            for cand in unvisited:
                if current_load + demand_np[cand] > C_CAP: continue
                dist = dist_matrix_np[current][cand]
                arr = current_time + (dist / V_SPD)
                if arr > late_np[cand]: continue 
                wait = max(0, early_np[cand] - arr)
                
                score = (dist * 2.5) + wait + (late_np[cand] * 0.1)
                if score < best_score:
                    best_score = score
                    best_next = cand
                    
            if best_next:
                route_nodes.append(best_next)
                unvisited.remove(best_next)
                dist = dist_matrix_np[current][best_next]
                arr = current_time + (dist / V_SPD)
                current_time = (arr if arr > early_np[best_next] else early_np[best_next]) + service_np[best_next]
                current_load += demand_np[best_next]
                current = best_next
            else:
                break
        smart_solution.extend(route_nodes)

    smart_initial_array = np.array(smart_solution, dtype=np.int32)
    print(f"-> Python Smart Injector Devrede. Baslangic Rotasi Hazir.")

    # Numba JIT Isınma
    print("-> Makine Kodu Derleniyor... Lutfen bekleyin.")
    PENALTY_VEHICLE = 10000.0 if is_clustered else 5000.0
    PENALTY_LATE = 999999.0
    _ = run_numba_sa(smart_initial_array, dist_matrix_np, demand_np, early_np, late_np, service_np, st_indices, depot_idx, V_SPD, C_CAP, Q_BATT, H_DIS, G_CHG, PENALTY_VEHICLE, PENALTY_LATE, 10.0, 0.1, 1, 0.9)
    
    # Hızlı ama İsabetli Parametreler
    INITIAL_TEMP = 2000.0
    MIN_TEMP = 0.01
    ITER_PER_TEMP = 4000  # 35 saniye bekleme diye yarıya indirdik
    COOLING_RATE = 0.99
    
    print("-> Derleme Tamamlandi! QUANTUM C-Speed Motoru calisiyor...")
    start_time = timer.time() 
    
    best_chrom, best_dist, best_veh = run_numba_sa(
        smart_initial_array, dist_matrix_np, demand_np, early_np, late_np, service_np, st_indices, depot_idx,
        V_SPD, C_CAP, Q_BATT, H_DIS, G_CHG, PENALTY_VEHICLE, PENALTY_LATE,
        INITIAL_TEMP, MIN_TEMP, ITER_PER_TEMP, COOLING_RATE
    )
                
    end_time = timer.time() 
    gercek_mesafe = best_dist - (int(best_dist // 999999.0) * 999999.0)
    
    print("\n==========================================") 
    print(f"🏁 EVRIM TAMAMLANDI! (Sure: {end_time - start_time:.4f} sn)") 
    print(f"-> Harita: {SECILEN_VERI}")
    print(f"-> Kullanilan Arac Sayisi: {best_veh}") 
    print(f"-> Toplam Kat Edilen Gercek Mesafe: {gercek_mesafe:.2f} Metre") 
    print("==========================================") 

if __name__ == "__main__": 
    main()