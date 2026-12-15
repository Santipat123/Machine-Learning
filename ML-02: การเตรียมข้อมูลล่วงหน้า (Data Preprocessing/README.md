# EEG Clustering for Behavior & State Analysis

โปรเจกต์การเรียนรู้แบบไม่มีผู้สอน (Unsupervised Learning) สำหรับจัดกลุ่มข้อมูล **คลื่นไฟฟ้าสมอง (Electroencephalography: EEG)** เพื่อศึกษาความคล้ายคลึงของรูปแบบคลื่นสมองและวิเคราะห์สภาวะหรือพฤติกรรมที่เกี่ยวข้อง โดยครอบคลุมตั้งแต่การเตรียมข้อมูล การปรับสเกลและลดมิติ การจัดกลุ่มด้วย **K-Means** การประเมินผล และการสร้างรายงาน/กราฟประกอบ

## ชุดข้อมูลที่ใช้อ้างอิง (Datasets)

* **EEG Dataset (Kaggle):** [samnikolas/eeg-dataset](https://www.kaggle.com/datasets/samnikolas/eeg-dataset)
* **EEG Emotion and Stress Recognition Dataset (Kaggle):** [freshersstaff/eeg-emotion-and-stress-recognition-dataset](https://www.kaggle.com/datasets/freshersstaff/eeg-emotion-and-stress-recognition-dataset)

## ข้อมูลนำเข้าและขั้นตอนการทำงาน (Input Data & Pipeline)

1. **ข้อมูลนำเข้า (Input Data):** ข้อมูลสัญญาณหรือคุณลักษณะของคลื่นไฟฟ้าสมอง (EEG) ในรูปแบบตาราง `.csv` โดยแต่ละแถวแทนช่วงเวลาหรือตัวอย่างการวัด และคอลัมน์แทนค่าฟีเจอร์เชิงตัวเลข (อาจมีคอลัมน์ป้ายกำกับอ้างอิง เช่น อารมณ์/ความเครียด/เงื่อนไข เพื่อใช้เปรียบเทียบภายหลัง)
2. **การเตรียมข้อมูล (Preprocessing):** ทำความสะอาดข้อมูล (จัดการค่า `NaN` และ `inf`), คัดเลือกฟีเจอร์เชิงตัวเลข, ปรับสเกลข้อมูลด้วย `StandardScaler` และลดมิติด้วย `PCA`
3. **กระบวนการเรียนรู้ (Clustering):** ทดลองจัดกลุ่มด้วยอัลกอริทึม K-Means (`k-means++`) ในหลายค่า `k` และเปรียบเทียบการตั้งค่าพารามิเตอร์
4. **การประเมินผลและบันทึกผล (Evaluation & Export):** วัดผลด้วย **Silhouette Score**, **Inertia**, และ (หากมีป้ายกำกับอ้างอิง) **Purity**, **ARI**, **NMI** พร้อมบันทึกตารางผลลัพธ์ลง `results/` และกราฟลง `figures/`

### ผังงานการทำงาน (Workflow Flowchart)

```mermaid
flowchart TD
    A[เริ่มต้น: โหลดชุดข้อมูล EEG จาก CSV] --> B[ทำความสะอาดข้อมูล: จัดการ NaN / inf และแยกฟีเจอร์ตัวเลข]
    B --> C[ปรับสเกลข้อมูลด้วย StandardScaler]
    C --> D[ลดมิติข้อมูลด้วย PCA]
    D --> E[ทดลองจัดกลุ่มด้วย K-Means หลายค่า k และพารามิเตอร์]
    E --> F[ประเมินผล: Silhouette, Inertia และ Purity / ARI / NMI]
    F --> G[บันทึกตารางผลลัพธ์ .csv และสร้างกราฟ .png]
    G --> H[วิเคราะห์ลักษณะแต่ละคลัสเตอร์เทียบกับพฤติกรรม/อารมณ์]
    H --> I[สิ้นสุด]

eeg-clustering/
├── eeg_cluster_run.py     # สคริปต์หลักสำหรับรันกระบวนการทั้งหมดตั้งแต่ต้นจนจบ
├── load_data.py           # โหลดไฟล์ชุดข้อมูล EEG (.csv) และป้ายกำกับอ้างอิง
├── preprocess.py          # ทำความสะอาดข้อมูล ปรับสเกล และทำ PCA
├── clustering.py          # จัดกลุ่มด้วย K-Means และทดลองช่วงค่า k
├── evaluation.py          # คำนวณค่าตัวชี้วัดและสรุปผลการจัดกลุ่ม
├── plot_results.py        # สร้างและบันทึกกราฟผลลัพธ์ลงโฟลเดอร์ figures/
├── requirements.txt       # รายการไลบรารี Python ที่ต้องใช้
├── data/                  # วางไฟล์ชุดข้อมูล EEG (.csv)
├── results/               # ไฟล์ .csv ที่บันทึกผลลัพธ์และค่าตัวชี้วัด
├── figures/               # ไฟล์กราฟ .png ที่สร้างขึ้นจากการทดลอง
└── README.md              # คู่มือการใช้งานและสรุปผลการทดลอง

python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

.\.venv\Scripts\python.exe eeg_cluster_run.py

data/

.\.venv\Scripts\python.exe eeg_cluster_run.py
