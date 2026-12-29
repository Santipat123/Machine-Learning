# ML-03-EEG-Classification

**ML-03-EEG-Classification** เป็นโปรเจกต์ Python ที่ใช้ **Decision Tree** เพื่อจำแนกสภาวะ/พฤติกรรมจากข้อมูลคลื่นไฟฟ้าสมอง (**Electroencephalography: EEG**) จำนวน 32 แชนเนล โดยครอบคลุมตั้งแต่การดึงข้อมูลจริง การสำรวจข้อมูล การเตรียมข้อมูล การฝึกสอนโมเดล การปรับจูนพารามิเตอร์ ไปจนถึงการทดสอบและบันทึกผลเป็นไฟล์ `.csv` พร้อมกราฟ

## ผังการทำงาน (Pipeline Flowchart)

```mermaid
flowchart TD
    A["เริ่มต้น: run_proj.py"] --> B["load_data.py<br/>ดึงข้อมูล samnikolas/eeg-dataset ผ่าน kagglehub"]
    B --> C["plot_data.py<br/>สร้างกราฟ EDA (Class, Histogram, Correlation)"]
    C --> D["preprocess.py<br/>ลบคอลัมน์ว่าง, เติม median, แบ่ง Stratified 80/20"]
    D --> E["decision_tree.py<br/>โมเดล Decision Tree ตั้งต้น (Baseline)"]
    D --> F["fine_tune.py<br/>Depth Curve และ GridSearchCV (5-Fold)"]
    E --> G["dt_test.py<br/>เปรียบเทียบผล, Confusion Matrix และ Classification Report"]
    F --> G
    G --> H["เติมผลลัพธ์ใน README.md และจบการทำงาน"]
```

## ชุดข้อมูลและการตั้งค่าการทดลอง

| หัวข้อ | รายละเอียด |
| :--- | :--- |
| ชุดข้อมูล | [Kaggle EEG Dataset (samnikolas)](https://www.kaggle.com/datasets/samnikolas/eeg-dataset) ผ่าน `kagglehub` |
| ข้อมูลดิบ | `features_raw.csv` จำนวน 8,064 แถว × 33 คอลัมน์ (32 แชนเนล EEG และ 1 คอลัมน์ว่าง) |
| ค่าที่หายไป | ลบคอลัมน์ขยะที่ว่างทั้งหมด (`Unnamed: 32`) และเติมค่าว่างที่เหลือด้วย `median` |
| การเตรียมข้อมูล | เลือกเฉพาะฟีเจอร์ตัวเลข แปลงป้ายกำกับด้วย `LabelEncoder` และแบ่งแบบ Stratified |
| ฟีเจอร์ | สัญญาณคลื่นสมอง 32 แชนเนล (`Fp1`, `AF3`, `F3`, `F7`, ..., `PO4`, `O2`) |
| ป้ายกำกับคลาส | คอลัมน์ `label`/ป้ายกำกับจากไฟล์ (หรือสร้าง 3 กลุ่ม `Cluster_0`, `Cluster_1`, `Cluster_2` เพื่อทดสอบ Pipeline) |
| แบ่ง Train / Test | 80 / 20 แบบ Stratified (`random_state=42`) |
| อัลกอริทึม | `DecisionTreeClassifier` (`random_state=42`) |
| โมเดล | Baseline (ค่าเริ่มต้น) เทียบกับ Tuned (`GridSearchCV`) |
| การปรับจูน | `GridSearchCV` แบบ 5-fold StratifiedKFold, `scoring="accuracy"` |
| ตัวชี้วัด | Accuracy, Precision, Recall, F1 (macro), Depth, Leaves และ Confusion Matrix |

## โครงสร้างโปรเจกต์

```text
ML-03-EEG-Classification/
├── run_proj.py           # รันครบทุกขั้นตอน 1 -> 6
├── load_data.py          # Step 1: โหลดข้อมูลจาก kagglehub และสรุปข้อมูลดิบ
├── plot_data.py          # Step 2: สร้างกราฟสำรวจข้อมูล (EDA)
├── preprocess.py         # Step 3: ทำความสะอาดข้อมูล และแบ่ง Train/Test
├── decision_tree.py      # Step 4: ฝึกสอนโมเดล Baseline
├── fine_tune.py          # Step 5: ปรับจูนพารามิเตอร์ด้วย GridSearchCV
├── dt_test.py            # Step 6: ทดสอบและเปรียบเทียบผลลัพธ์โมเดล
├── requirements.txt
├── data_/
├── result_csv/
├── result_plot/
└── model/
```

## ประสิทธิภาพการจำแนกประเภท

| โมเดล | Accuracy | Precision | Recall | F1 (macro) | Depth | Leaves |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Decision Tree, baseline | TBD | TBD | TBD | TBD | TBD | TBD |
| Decision Tree, tuned | TBD | TBD | TBD | TBD | TBD | TBD |

### รายละเอียดรายคลาสของโมเดล Tuned

| คลาส | Precision | Recall | F1-score | Support |
| :--- | :---: | :---: | :---: | :---: |
| Cluster_0 | TBD | TBD | TBD | TBD |
| Cluster_1 | TBD | TBD | TBD | TBD |
| Cluster_2 | TBD | TBD | TBD | TBD |
| macro avg | TBD | TBD | TBD | TBD |

**สรุปผล:** เติมค่าจริงหลังรัน `run_proj.py` จากไฟล์ `result_csv/06_model_comparison.csv` และ `result_csv/06_per_class_tuned.csv`

## การปรับจูนพารามิเตอร์

- **พารามิเตอร์ที่ดีที่สุด:** เติมจากผลลัพธ์ของ `fine_tune.py` (`result_csv/05_grid_results.csv`) หลังรันจริง
- **ข้อสรุป:** การจำกัดขนาดต้นไม้ด้วย `max_depth` และเงื่อนไขใบ (`min_samples_leaf`, `min_samples_split`) ช่วยลดความซับซ้อนและป้องกัน Overfitting ได้ดีกว่าโมเดลตั้งต้น

## กราฟผลลัพธ์

<table>
  <tr>
    <td align="center" width="50%"><img src="result_plot/06_confusion_matrix_tuned.png" alt="Confusion Matrix (Tuned)"></td>
    <td align="center" width="50%"><img src="result_plot/05_best_feature_importance.png" alt="Top 10 Feature Importance (Tuned)"></td>
  </tr>
  <tr>
    <td align="center" width="50%"><img src="result_plot/05_depth_curve.png" alt="CV Accuracy vs max_depth"></td>
    <td align="center" width="50%"><img src="result_plot/06_compare_models.png" alt="Baseline vs Tuned"></td>
  </tr>
</table>

## วิธีติดตั้งและใช้งาน

```powershell
$py = "C:\Users\Santipat\AppData\Local\Programs\Python\Python311\python.exe"
& $py -m pip install --upgrade pip
& $py -m pip install -r requirements.txt
& $py .\run_proj.py
```

## เทคโนโลยีที่ใช้

- **Python 3.11** · **kagglehub** · **NumPy** · **Pandas** · **Scikit-learn** · **Matplotlib** · **Seaborn** · **Joblib**

## Model Evaluation & Results

- **Data Pipeline:** ดึงข้อมูลจาก Kaggle (`samnikolas/eeg-dataset`) และรันครบทุกขั้นตอนผ่าน `run_proj.py`
- **Best Hyperparameters:** `TBD` *(เติมหลังรัน `fine_tune.py` เช่น `criterion='gini'`, `max_depth=...`, `min_samples_leaf=...`, `min_samples_split=...`)*
- **Cross-Validation (`best_score_`):** `TBD`
- **Tree Structure:** `depth=TBD`, `n_leaves=TBD`

> Note: เมื่อรัน `run_proj.py` เสร็จแล้ว สามารถนำตัวเลขจาก `result_csv/06_model_comparison.csv` และค่า `Best CV acc` จากหน้าจอ Terminal มาแทนที่คำว่า `TBD` เพื่อสรุปผลส่งงานได้อย่างสมบูรณ์
