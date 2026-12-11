import time
import random
import pandas as pd
from bs4 import BeautifulSoup
from selenium.webdriver.common.by import By
import undetected_chromedriver as uc

def jalankan_scraper():
    # 1. Tetapkan Rentang Waktu Target
    TANGGAL_AWAL = pd.to_datetime("2024-01-01")
    TANGGAL_AKHIR = pd.to_datetime("2025-12-31")
    
    options = uc.ChromeOptions()
    options.add_argument('--window-size=1920,1080')
    driver = uc.Chrome(options=options)
    
    data_ulasan = []
    offset = 0 
    halaman_maksimal = 500
    berhenti_scraping = False
    
    for halaman in range(halaman_maksimal):
        if berhenti_scraping:
            break
            
        print(f"\n--- Memindai Halaman {halaman + 1} ---")
        
        # 2. Logika Pagination
        if offset == 0:
            url = "https://www.tripadvisor.com/Attraction_Review-g297697-d3708778-Reviews-Beachwalk_Shopping_Center-Kuta_Kuta_District_Badung_Regency_Bali.html"
        else:
            url = f"https://www.tripadvisor.com/Attraction_Review-g297697-d3708778-Reviews-or{offset}-Beachwalk_Shopping_Center-Kuta_Kuta_District_Badung_Regency_Bali.html"
            
        driver.get(url)
        
        # Jeda waktu standar langsung dijalankan di semua halaman
        print("Menunggu halaman dimuat...")
        time.sleep(random.uniform(5.5, 8.5))
        
        print("Menggulir ke bawah...")
        driver.execute_script("window.scrollBy(0, 1500);")
        time.sleep(random.uniform(2.5, 4.5))
        driver.execute_script("window.scrollBy(0, 1500);")
        time.sleep(random.uniform(3.0, 5.0))
        
        soup = BeautifulSoup(driver.page_source, 'html.parser')
        reviews = soup.find_all('div', attrs={'data-automation': 'reviewCard'})
        
        if not reviews:
            print("Tidak ada ulasan terdeteksi di halaman ini.")
            break
            
        for review in reviews:
            try:
                # Ekstrak Nama
                user_name_elem = review.find('a', class_='BMQDV Ci BF SwZTJ FGwzt ukgoS')
                user_name = user_name_elem.text.strip() if user_name_elem else "Tidak Ada Nama"
                
                # Ekstrak Tanggal
                tanggal_elem = review.find('div', class_='biGQs VImYz xUqsL navcl')
                if tanggal_elem:
                    teks_tanggal_mentah = tanggal_elem.text.strip()
                    tanggal_str = teks_tanggal_mentah.replace("Written ", "")
                else:
                    tanggal_str = ""
                
                # Ekstrak Teks Ulasan
                semua_teks = review.find_all('span', class_='yCeTE')
                if len(semua_teks) >= 2:
                    teks_ulasan = semua_teks[-1].text.strip()
                elif len(semua_teks) == 1:
                    teks_ulasan = semua_teks[0].text.strip()
                else:
                    teks_ulasan = "Tidak Ada Teks"
                    
                # Ekstrak Rating
                rating_element = review.find('svg', class_='UctUV')
                if rating_element and rating_element.find('title'):
                    rating_text = rating_element.find('title').text.strip()
                    rating = float(rating_text.split(' ')[0])
                else:
                    rating = 0.0
                
                # 3. Logika Filter Tanggal
                if tanggal_str:
                    try:
                        tanggal_obj = pd.to_datetime(tanggal_str)
                        tanggal_format = tanggal_obj.strftime('%Y-%m-%d')
                        
                        if TANGGAL_AWAL <= tanggal_obj <= TANGGAL_AKHIR:
                            data_ulasan.append([user_name, tanggal_format, rating, teks_ulasan])
                            print(f"[SIMPAN] {tanggal_format} | {user_name} | Rating: {rating}")
                        
                        elif tanggal_obj < TANGGAL_AWAL:
                            print(f"\n[STOP] Ditemukan ulasan dari {tanggal_format}. Menghentikan scraping karena sudah melewati 2024.")
                            berhenti_scraping = True
                            break
                            
                        else:
                            print(f"[LEWATI] {tanggal_format} | {user_name} (Masih terlalu baru, belum masuk 2025)")
                            
                    except Exception as e:
                        print(f"Gagal parse tanggal '{tanggal_str}': {e}")
                        continue
                        
            except Exception as e:
                print(f"Gagal memproses satu ulasan: {e}")
                continue
        
        offset += 10
        
    driver.quit()
    
    # 4. Menyimpan Data ke CSV
    if data_ulasan:
        df = pd.DataFrame(data_ulasan, columns=["Nama Pengguna", "Tanggal", "Rating", "Teks Ulasan Mentah"])
        nama_file = "Dataset_Beachwalk_Shopping_Center_2024_2025.csv"
        df.to_csv(nama_file, index=False, encoding='utf-8')
        print(f"\n=== SUKSES! ===")
        print(f"Total {len(data_ulasan)} ulasan berhasil disimpan ke file: {nama_file}")
    else:
        print("\nSelesai, tetapi tidak ada data ulasan yang ditemukan dalam rentang waktu tersebut.")

if __name__ == '__main__':
    jalankan_scraper()