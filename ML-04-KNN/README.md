# ML-04-KNN: การจำแนกระดับการใช้ไฟฟ้าภายในครัวเรือน

โครงงานนี้ศึกษา **K-Nearest Neighbors (KNN)** เพื่อจำแนกการใช้ไฟฟ้ารายชั่วโมงเป็น 4 ระดับ ได้แก่ ต่ำ, ปานกลางค่อนไปต่ำ, ปานกลางค่อนไปสูง และสูง ใช้ชุดข้อมูล [Electric Power Consumption จาก Kaggle](https://www.kaggle.com/datasets/uciml/electric-power-consumption-data-set) ซึ่งบันทึกการใช้ไฟฟ้าของบ้านหนึ่งหลังในประเทศฝรั่งเศสทุก 1 นาที

ชุดข้อมูลมีข้อมูลดิบ 2,075,259 แถว ตั้งแต่เดือนธันวาคม 2006 ถึงพฤศจิกายน 2010 หลังรวมเป็นรายชั่วโมงและคัดชั่วโมงที่ข้อมูลเพียงพอ เหลือ 34,151 ชั่วโมงในการทดลองนี้

## ผังงาน

![ผังงานการจำแนกด้วย KNN](_plot_result/workflow.png)

## ข้อมูลนำเข้าและการเตรียมข้อมูล

- ไฟล์ต้นทาง `household_power_consumption.txt` คั่นคอลัมน์ด้วย `;` และมีวันที่ เวลา กับค่าการวัดไฟฟ้า
- แปลง `?` และช่องว่างเป็นค่าว่าง แปลงตัวเลขและวันเวลา แล้วเรียงตามเวลา
- รวมค่าราย 1 นาทีเป็นค่าเฉลี่ยรายชั่วโมง เก็บชั่วโมงที่มี `Global_active_power` อย่างน้อย 45 นาที
- แบ่งข้อมูลตามลำดับเวลาเป็น train 60%, validation 20% และ test 20%
- สร้างป้ายกำกับ 4 ระดับจากควอนไทล์ 25%, 50% และ 75% ของ `Global_active_power` ในชุดฝึกเท่านั้น
- ใช้ `Global_reactive_power`, `Voltage`, `Sub_metering_1` ถึง `Sub_metering_3` และตัวแปรเวลาแบบ sine/cosine เป็นฟีเจอร์ ส่วน `Global_active_power` ใช้สร้างคลาสและไม่ป้อนเข้าโมเดล
- เติมค่าที่หายด้วยมัธยฐานและปรับมาตรฐานด้วย StandardScaler ซึ่ง fit กับชุดฝึกเท่านั้น

## กระบวนการเรียนรู้และประเมินผล

ทดลองจำนวนเพื่อนบ้าน K = 3, 7, 13, 19 และ 29 ใช้ระยะทาง Euclidean และให้น้ำหนักเพื่อนบ้านเท่ากัน เลือก K ที่ได้ macro-F1 สูงสุดบน validation แล้วประเมินโมเดลที่เลือกบน test ซึ่งเป็นข้อมูลช่วงเวลาท้ายที่ไม่ได้ใช้เลือกโมเดล

รายงาน Accuracy, macro precision, macro recall, macro-F1, คะแนนรายคลาส และ confusion matrix การแบ่งตามเวลาประเมินการจำแนกในช่วงข้อมูลภายหลัง ส่วนคลาสที่ได้เป็นระดับสัมพัทธ์ของบ้านตัวอย่างนี้

## วิธีติดตั้งและใช้งาน

ใช้ Python 3.10 ขึ้นไป ดาวน์โหลดชุดข้อมูลจาก [Kaggle](https://www.kaggle.com/datasets/uciml/electric-power-consumption-data-set) แล้วเปิด terminal ที่โฟลเดอร์ `ML-04-KNN`:

```bash
python -m venv .venv
python -m pip install -r requirements.txt
```

วางไฟล์ TXT ที่แตกจากชุดข้อมูลไว้ใน `_data/` แล้วรัน:

```bash
python KNN_main.py --data _data/household_power_consumption.txt
```

หรือระบุ ZIP ที่ดาวน์โหลดไว้ได้โดยตรง:

```bash
python KNN_main.py --data _data/household_power_consumption.zip
```

ไฟล์ ZIP ต้องมี `household_power_consumption.txt` อยู่ภายใน ตัวชุดข้อมูลไม่ได้เก็บใน repository เนื่องจากมีขนาดใหญ่และเป็นข้อมูลจากแหล่งภายนอก บน Windows สามารถใช้คำสั่งนี้หลังเปิด virtual environment:

```powershell
.\.venv\Scripts\python.exe KNN_main.py --data _data\household_power_consumption.txt
```

## โครงสร้างโฟลเดอร์

```text
ML-04-KNN/
|-- KNN_main.py          # จุดเริ่มรัน
|-- main.py              # wrapper รองรับชื่อเดิม
|-- power_data.py        # wrapper รองรับชื่อเดิม
|-- knn_model.py         # wrapper รองรับชื่อเดิม
|-- visualize.py         # wrapper รองรับชื่อเดิม
|-- README.md
|-- requirements.txt
|-- .gitignore
|-- _code/
|   |-- main.py          # ควบคุมขั้นตอนทดลอง
|   |-- power_data.py    # อ่านและเตรียมข้อมูล
|   |-- knn_model.py     # ฝึก เลือก K และประเมินผล
|   `-- visualize.py     # สร้างกราฟและผังงาน
|-- _evaluation/         # คะแนนและ confusion matrix
|-- _plot_result/        # ผังงานและกราฟผลทดลอง
|-- _result/             # ผลทำนายชุดทดสอบ
|-- figures/             # สำเนากราฟสำหรับเปิดดู
`-- results/             # สำเนาผล CSV สำหรับเปิดดู
```

implementation หลักอยู่ใน `_code/` และสั่งรันผ่าน `KNN_main.py` ผลหลักถูกเก็บในโฟลเดอร์ที่ขึ้นต้นด้วย `_`; `figures/` และ `results/` เป็นสำเนาที่โปรแกรมอัปเดตพร้อมกันเมื่อรันใหม่

## ผลการทดลอง

จากการรันกับชุดข้อมูลนี้ เลือก K = **19** และประเมินกับข้อมูล test จำนวน 6,831 ชั่วโมง

| ตัวชี้วัดชุดทดสอบ | ผล |
| --- | ---: |
| Accuracy | 62.57% |
| Macro precision | 63.86% |
| Macro recall | 66.08% |
| Macro-F1 | 62.68% |

| ระดับการใช้ไฟ | Precision | Recall | F1 | จำนวนชั่วโมงในชุดทดสอบ |
| --- | ---: | ---: | ---: | ---: |
| ต่ำ | 33.69% | 72.94% | 46.09% | 872 |
| ปานกลางค่อนไปต่ำ | 70.95% | 51.68% | 59.80% | 2,651 |
| ปานกลางค่อนไปสูง | 74.68% | 63.83% | 68.83% | 2,010 |
| สูง | 76.12% | 75.89% | 76.00% | 1,298 |

จุดแบ่งคลาสจากชุดฝึกคือ 0.321, 0.823 และ 1.649 kW คลาสต่ำมี F1 ต่ำที่สุด แสดงว่ารูปแบบของบางคลาสมีความใกล้เคียงกัน ผลนี้มาจากบ้านหนึ่งหลังและช่วงทดสอบชุดเดียว จึงไม่ควรสรุปแทนบ้านอื่น และไม่ได้ระบุพฤติกรรมหรืออุปกรณ์ของบุคคลใด

`_evaluation/summary.csv` เก็บคะแนนรวมและจุดแบ่งคลาส, `_evaluation/validation_k_scores.csv` เก็บคะแนนแต่ละ K, `_evaluation/per_class_metrics.csv` เก็บผลรายคลาส, `_evaluation/confusion_matrix.csv` เก็บจำนวนผลทำนาย และ `_result/test_predictions.csv` เก็บค่าจริงเทียบค่าทำนาย

## แหล่งข้อมูล

Hebrail, G. and Berard, A. (2006), *Individual Household Electric Power Consumption*, UCI Machine Learning Repository, [DOI: 10.24432/C58K54](https://doi.org/10.24432/C58K54). หน้าโหลดข้อมูล: [Kaggle dataset](https://www.kaggle.com/datasets/uciml/electric-power-consumption-data-set).
