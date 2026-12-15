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
