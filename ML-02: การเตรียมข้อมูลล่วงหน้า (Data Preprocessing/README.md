# ML-02-Clustering (EEG Clustering)

**EEG Clustering** เป็นโปรเจกต์ Python ที่ใช้อัลกอริทึม **K-Means** ในการจัดกลุ่มข้อมูลคลื่นไฟฟ้าสมอง (**Electroencephalography: EEG**) เพื่อวิเคราะห์พฤติกรรมและสภาวะทางอารมณ์/ความเครียด โดยครอบคลุมตั้งแต่การโหลดข้อมูล การทำความสะอาด การปรับสเกล การจัดกลุ่ม การประเมินผล และการลดมิติเพื่อแสดงผล พร้อมบันทึกผลลัพธ์เป็นไฟล์ `.csv` / `.txt` และสร้างกราฟประกอบอัตโนมัติ

## การตั้งค่าชุดข้อมูลและการทดลอง (Dataset and Experiment Setup)

| รายการตั้งค่า | รายละเอียด |
| :--- | :--- |
| ชุดข้อมูล (Dataset) | Kaggle EEG Dataset (`samnikolas/eeg-dataset`) และ EEG Emotion and Stress Recognition Dataset (`freshersstaff/eeg-emotion-and-stress-recognition-dataset`) |
| ไฟล์ข้อมูล | `data/eeg_dataset.csv` ในโฟลเดอร์ `data/` (ใช้คอลัมน์ `arousal` หรือคอลัมน์ป้ายกำกับอื่นเป็นตัวอ้างอิงในการเทียบผล) |
| รูปแบบสัญญาณ | ข้อมูลคุณลักษณะคลื่นไฟฟ้าสมองแต่ละช่วงเวลา (epoch/sample) ประกอบด้วยคอลัมน์ฟีเจอร์เชิงตัวเลขและคอลัมน์ป้ายกำกับอ้างอิง |
| การเตรียมข้อมูล (Preprocessing) | แปลงข้อมูลเป็นตัวเลข จัดการค่าสูญหายหรือผิดปกติ (`?`, `NA`, `null`, `NaN`) และตัดคอลัมน์ที่ว่างทั้งหมดออก |
| การปรับสเกล (Scaling) | Standardization (`(x - mean) / std` ให้ค่าเฉลี่ยเป็น 0 และส่วนเบี่ยงเบนมาตรฐานเป็น 1) |
| อัลกอริทึม | K-Means (`kmeans_numpy`, `n_clusters=4`, `max_iter=100`, `random_state=42`) |
| โมเดล / ค่า `k` | `k = 4` (แบ่งกลุ่มพฤติกรรม/สภาวะออกเป็น 4 กลุ่มหลัก สามารถปรับเปลี่ยนค่า `n_clusters` ในโค้ดได้) |
| การประเมินผล | วัดความเกาะกลุ่มด้วยค่า **Inertia** และความชัดเจนของการแยกกลุ่มด้วย **Silhouette Score** (แบบสุ่มตัวอย่าง `sample_size=2000`) ร่วมกับตารางไขว้ (Crosstab) เทียบกับป้ายกำกับจริง |
| การแสดงผลกราฟ | กราฟกระจายตัว PCA 2 มิติ (`PC 1` + `PC 2`) แยกสีตามคลัสเตอร์ บันทึกลงไฟล์ `figures/clusters_pca.png` |

## ผังงานการทำงาน (Workflow Flowchart)

```mermaid
flowchart TD
    A[เริ่มต้น: โหลดข้อมูลจาก data/eeg_dataset.csv] --> B[ทำความสะอาดข้อมูล: แปลงเป็นตัวเลขและจัดการค่า NaN]
    B --> C[ปรับสเกลข้อมูลด้วย Standardization]
    C --> D[จัดกลุ่มข้อมูลด้วย K-Means k=4]
    D --> E[คำนวณค่าตัวชี้วัด Inertia และ Silhouette Score]
    E --> F[บันทึกไฟล์ผลลัพธ์ .csv และ metrics.txt ลง results/]
    F --> G[ลดมิติด้วย PCA 2D และสร้างกราฟลง figures/clusters_pca.png]
    G --> H[วิเคราะห์พฤติกรรมและสภาวะของแต่ละคลัสเตอร์]
    H --> I[สิ้นสุด]
```

```text
ML-02 การเตรียมข้อมูลล่วงหน้า (Data Preprocessing)/
├── k_cluster_run.py      # สคริปต์หลักรวมทุกขั้นตอน (โหลดข้อมูล เตรียมข้อมูล K-Means ประเมินผล และพล็อตกราฟ)
├── requirements.txt      # รายการไลบรารี Python ที่ต้องใช้
├── data/                 # โฟลเดอร์เก็บไฟล์ชุดข้อมูลต้นฉบับ (eeg_dataset.csv)
├── results/              # บันทึก clustered_data.csv, cluster_means.csv, metrics.txt และ label_crosstab.csv
├── figures/              # บันทึกไฟล์กราฟ clusters_pca.png
└── README.md             # เอกสารอธิบายวิธีการใช้งานและสรุปผลการทดลอง
```
## ผลการทดลอง (Experimental Results)

- **ชุดข้อมูลและขนาดข้อมูล:** ข้อมูลคลื่นไฟฟ้าสมอง (EEG) จำนวน `2,000` ตัวอย่าง ประกอบด้วยฟีเจอร์/ตัวแปรเชิงตัวเลข `9` คอลัมน์ (`subject_id`, `session_id`, `age`, `eeg_mean`, `eeg_std`, `eeg_max`, `eeg_min`, `valence`, `stress`) และป้ายกำกับอ้างอิง `label` (`0`, `1`, `2`)
- **การเตรียมข้อมูลและปรับสเกล:** หลังทำความสะอาดค่าสูญหาย/ค่าไม่จำกัด (`NaN`, `inf`) และปรับสเกลด้วย Standardization (`(x - mean) / std`) ได้เมทริกซ์ฟีเจอร์ขนาด `(2000, 9)` และฉายภาพ 2 มิติด้วย PCA (`(2000, 2)`)
- **การตั้งค่าโมเดล:** ใช้ขั้นตอนวิธี K-Means Clustering (`kmeans_numpy`) โดยกำหนดจำนวนกลุ่มที่ `k = 4` (`max_iter = 100`, `random_state = 42`)

| ตัวชี้วัด (Metric) | ค่าที่วัดได้ | การแปลผลเบื้องต้น |
| :--- | :---: | :--- |
| **Silhouette Score (approx)** | `0.0794` | การแยกตัวของกลุ่มในพื้นที่ 9 มิติยังคาบเกี่ยวกันค่อนข้างมาก |
| **Inertia** | `14584.4853` | ผลรวมระยะทางกำลังสองของข้อมูลไปยังจุดศูนย์กลางกลุ่ม (`608`, `386`, `410`, `596` สมาชิกต่อกลุ่ม) |

*(ดูตารางค่าเฉลี่ยรายกลุ่ม `cluster_means.csv` ตารางเทียบป้ายกำกับ `label_crosstab.csv` และกราฟเพิ่มเติมได้ในโฟลเดอร์ `results/` และ `figures/`)*

## สรุป (Summary)

จากการทดลองใช้ K-Means Clustering จัดกลุ่มข้อมูลคลื่นไฟฟ้าสมอง (EEG) จำนวน `2,000` ตัวอย่าง หลังทำ Preprocessing และ Standardization ที่ `k = 4` ได้ค่า **Silhouette Score เท่ากับ `0.0794`** และ **Inertia เท่ากับ `14584.4853`** โดยแต่ละคลัสเตอร์มีสัดส่วนของป้ายกำกับ `label` (`0`, `1`, `2`) กระจายตัวใกล้เคียงกัน แต่มีความแตกต่างกันด้านค่าเฉลี่ยของตัวแปรสภาวะ เช่น กลุ่มที่ค่า `stress` สูงสุดและ `valence` ต่ำสุดเทียบกับกลุ่มที่ค่า `stress` ต่ำสุดและ `valence` สูงสุด

- **จุดแข็ง:** มีไปป์ไลน์ครบในไฟล์เดียว (`k_cluster_run.py`) ตั้งแต่โหลดข้อมูล ทำความสะอาด ปรับสเกล จัดกลุ่ม คำนวณตัวชี้วัด ไปจนถึงบันทึกไฟล์ผลลัพธ์และกราฟ PCA 2 มิติอัตโนมัติ
- **ข้อจำกัด:** ค่า Silhouette (`0.0794`) และตาราง `label_crosstab.csv` ชี้ว่าการจัดกลุ่มเชิงระยะทาง Euclidean บนตัวแปรชุดนี้ยังไม่แยกคลาสป้ายกำกับ `0, 1, 2` ออกจากกันได้ชัดเจนนัก และรวมตัวแปรบริบท (`subject_id`, `session_id`, `age`) เข้าไปคำนวณด้วย
- **แนวทางพัฒนาต่อ:** คัดเลือกเฉพาะฟีเจอร์สัญญาณและสภาวะ (`eeg_mean`, `eeg_std`, `eeg_max`, `eeg_min`, `valence`, `stress`) ทดลองปรับค่า `k` หรือใช้อัลกอริทึมอื่น เช่น GMM หรือ Agglomerative Clustering แล้วเปรียบเทียบผลเพิ่มเติม


## เอกสารอ้างอิง (References)

- Kaggle EEG Dataset (`samnikolas/eeg-dataset`): https://www.kaggle.com/datasets/samnikolas/eeg-dataset
- Kaggle EEG Emotion & Stress Recognition Dataset (`freshersstaff/eeg-emotion-and-stress-recognition-dataset`): https://www.kaggle.com/datasets/freshersstaff/eeg-emotion-and-stress-recognition-dataset
- Koelstra, S., et al. (2012). DEAP: A Database for Emotion Analysis; Using Physiological Signals. *IEEE Transactions on Affective Computing*, 3(1), 18–31.
- MacQueen, J. (1967). Some methods for classification and analysis of multivariate observations. *Proceedings of the Fifth Berkeley Symposium on Mathematical Statistics and Probability*, Vol. 1, pp. 281–297.
- Rousseeuw, P. J. (1987). Silhouettes: A graphical aid to the interpretation and validation of cluster analysis. *Journal of Computational and Applied Mathematics*, 20, 53–65.
