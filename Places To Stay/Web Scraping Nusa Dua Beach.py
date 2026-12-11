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
    halaman_maksimal = 300 
    berhenti_scraping = False
    
    for halaman in range(halaman_maksimal):
        if berhenti_scraping:
            break
            
        print(f"\n--- Memindai Halaman {halaman + 1} ---")
        
        # 2. Logika Pagination (PASTIKAN URL INI ADALAH URL HOTEL TARGET ANDA)
        if offset == 0:
            url = "https://www.tripadvisor.com/Hotel_Review-g297698-d302385-Reviews-Nusa_Dua_Beach_Hotel_Spa_Handwritten_Collection-Nusa_Dua_Benoa_South_Kuta_Badung_Regenc.html"
        else:
            url = f"https://www.tripadvisor.com/Hotel_Review-g297698-d302385-Reviews-or{offset}-Nusa_Dua_Beach_Hotel_Spa_Handwritten_Collection-Nusa_Dua_Benoa_South_Kuta_Badung_Regenc.html?"
            
        driver.get(url)
        
        print("Menunggu halaman dimuat...")
        time.sleep(random.uniform(5.5, 8.5))
        
        print("Menggulir ke bawah...")
        driver.execute_script("window.scrollBy(0, 1500);")
        time.sleep(random.uniform(2.5, 4.5))
        driver.execute_script("window.scrollBy(0, 1500);")
        time.sleep(random.uniform(3.0, 5.0))
        
        soup = BeautifulSoup(driver.page_source, 'html.parser')
        reviews = soup.find_all('div', attrs={'data-test-target': 'HR_CC_CARD'})
        
        if not reviews:
            print("Tidak ada ulasan terdeteksi di halaman ini.")
            break
            
        for review in reviews:
            try:
                # --- STRUKTUR EKSTRAKSI KHUSUS HOTEL ---
                
                # A. Ekstrak Nama
                nama_elem = review.find('span', class_='biGQs SewaP OgHoE')
                user_name = nama_elem.text.strip() if nama_elem else "Tidak Ada Nama"
                
                # B. Ekstrak Teks Ulasan
                teks_elem = review.find('span', class_='JguWG')
                teks_ulasan = teks_elem.text.strip() if teks_elem else "Tidak Ada Teks"
                    
                # C. Ekstrak Rating (Otomatis mengambil bubble pertama / rating utama)
                rating_elem = review.find('svg', class_='UctUV')
                if rating_elem and rating_elem.find('title'):
                    rating_text = rating_elem.find('title').text.strip()
                    rating = float(rating_text.split(' ')[0])
                else:
                    rating = 0.0
                    
                # --- D. Ekstrak & Format Tanggal Penulisan Ulasan ---
                info_penulis = review.find('span', class_='jbMzD c u')
                tanggal_obj = None
                tanggal_format = ""
                
                if info_penulis:
                    teks_info = info_penulis.text.strip()
                    if "wrote a review" in teks_info:
                        tanggal_str = teks_info.split("wrote a review")[-1].strip()
                        try:
                            # Langsung konversi "Oct 2026" menjadi objek waktu Pandas
                            tanggal_obj = pd.to_datetime(tanggal_str)
                            # Langsung jadikan format resmi YYYY-MM-DD (Contoh: 2026-10-01)
                            tanggal_format = tanggal_obj.strftime('%Y-%m-%d')
                        except Exception as e:
                            # Abaikan jika gagal parse (misal TripAdvisor menulis "Yesterday" / "Today")
                            pass
                
                # --- 3. Logika Filter Tanggal (Sekarang Jauh Lebih Bersih) ---
                if tanggal_obj:
                    if TANGGAL_AWAL <= tanggal_obj <= TANGGAL_AKHIR:
                        data_ulasan.append([user_name, tanggal_format, rating, teks_ulasan])
                        print(f"[SIMPAN] {tanggal_format} | {user_name} | Rating: {rating}")
                    
                    elif tanggal_obj < TANGGAL_AWAL:
                        print(f"\n[STOP] Ditemukan ulasan dari {tanggal_format}. Menghentikan scraping.")
                        berhenti_scraping = True
                        break
                        
                    else:
                        print(f"[LEWATI] {tanggal_format} | {user_name} (Masih terlalu baru)")
                        
            except Exception as e:
                print(f"Gagal memproses satu ulasan: {e}")
                continue
        
        offset += 10
        
        # Fitur Auto-Save
        if data_ulasan:
            pd.DataFrame(data_ulasan, columns=["Nama", "Tanggal", "Rating", "Teks"]).to_csv("Dataset_Hotel_AutoSave.csv", index=False, encoding='utf-8')
        
    driver.quit()
    
    if data_ulasan:
        df = pd.DataFrame(data_ulasan, columns=["Nama Pengguna", "Tanggal", "Rating", "Teks Ulasan Mentah"])
        nama_file = "Dataset_Nusa_Dua_Beach_Hotel_2024_2025.csv"
        df.to_csv(nama_file, index=False, encoding='utf-8')
        print(f"\n=== SUKSES! Total {len(data_ulasan)} ulasan disimpan ke: {nama_file} ===")

if __name__ == '__main__':
    jalankan_scraper()