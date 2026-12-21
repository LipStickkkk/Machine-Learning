# ML-03-Classification

โครงการทดลองจำแนกระดับการใช้ไฟฟ้ารายชั่วโมงด้วย **Decision Tree** เพื่อศึกษารูปแบบการใช้พลังงานในครัวเรือน แบ่งเป็น Low, Medium และ High โค้ดและการทดลองเขียนขึ้นใหม่สำหรับโครงการนี้

## ข้อมูลนำเข้า

ใช้ [Individual Household Electric Power Consumption](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption) จาก UCI ซึ่งมีข้อมูลหนึ่งครัวเรือนในฝรั่งเศส 2,075,259 แถว วัดทุกนาทีระหว่างปี 2006–2010 โดยใช้ข้อมูลรายชั่วโมงที่จัดเตรียมจาก UCI

- `Global_active_power` เป็นกำลังไฟฟ้าเฉลี่ยหน่วย kW ใช้สร้างคำตอบของแต่ละชั่วโมง
- `Global_reactive_power`, `Voltage` และ `Sub_metering_1` ถึง `Sub_metering_3` ใช้เป็นคุณลักษณะของชั่วโมงเดียวกัน
- เวลาใช้สร้างคุณลักษณะชั่วโมง วันในสัปดาห์ เดือน และวันสุดสัปดาห์
- ไม่ใช้ `Global_active_power` หรือ `Global_intensity` เป็นตัวแปรนำเข้า

ชุดข้อมูลไม่มีป้ายระดับการใช้ไฟฟ้าสำเร็จรูป จึงสร้างป้ายจากควอนไทล์ 1/3 และ 2/3 ของกำลังไฟฟ้าเฉลี่ยรายชั่วโมงในชุดฝึกเท่านั้น

| ระดับ | เกณฑ์จากการทดลอง |
|---|---|
| Low | ≤ 0.3916 kW |
| Medium | > 0.3916 และ ≤ 1.4054 kW |
| High | > 1.4054 kW |

เกณฑ์ในตารางปัดเศษเพื่อให้อ่านง่าย ค่าที่ใช้จริงอยู่ใน [experiment.json](result_csv/experiment.json)

## การเตรียมข้อมูล

อ่านข้อมูลเป็นช่วงเพื่อลดการใช้หน่วยความจำ ลบแถวที่ขาดค่าที่จำเป็น แล้วหาค่าเฉลี่ยรายชั่วโมงโดยเก็บเฉพาะชั่วโมงที่มีข้อมูลอย่างน้อย 45 นาที สร้างคุณลักษณะเวลาแบบ sine และ cosine เพื่อให้เวลาเป็นวงรอบ

เรียงข้อมูลตามเวลาแล้วแบ่งเป็นชุดฝึก 60% ชุดตรวจสอบ 20% และชุดทดสอบ 20% ได้ 20,490, 6,830 และ 6,831 ชั่วโมงตามลำดับ ชุดทดสอบไม่ถูกใช้เลือกพารามิเตอร์

## กระบวนการเรียนรู้

Decision Tree แบ่งข้อมูลด้วยเงื่อนไขบนคุณลักษณะเพื่อเพิ่มความบริสุทธิ์ของกลุ่ม ทดลองความลึก ขนาดใบขั้นต่ำ และเกณฑ์ Gini หรือ Entropy จำนวน 24 ชุดพารามิเตอร์ เลือกด้วย Macro F1 บนชุดตรวจสอบ จากนั้นฝึกโมเดล baseline และโมเดลที่เลือกใหม่ด้วยชุดฝึกและชุดตรวจสอบรวมกัน

## ผังงาน

![ผังงานการจำแนก](result_plot/workflow.png)

## การประเมินและผลการทดลอง

วัดผลบนช่วงเวลาทดสอบที่กันไว้ โดย Precision, Recall และ F1 ใช้ค่าเฉลี่ยแบบ macro ของทั้งสามคลาส

| โมเดล | Accuracy | Precision | Recall | F1 | ความลึก | จำนวนใบ |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 74.19% | 74.48% | 74.93% | 74.69% | 39 | 4,639 |
| Tuned | 77.94% | 78.29% | 79.10% | 78.52% | 12 | 360 |

โมเดลที่เลือกใช้ `max_depth=12`, `min_samples_leaf=40` และ `criterion=gini` มี Macro F1 บนชุดตรวจสอบ 78.31% และ Accuracy บนชุดทดสอบสูงกว่า baseline ประมาณ 3.75 จุดเปอร์เซ็นต์

![Confusion matrix](result_plot/confusion_tuned.png)

![Feature importance](result_plot/feature_importance.png)

ค่า importance ของ `Sub_metering_3` สูงที่สุดประมาณ 0.551 ในโมเดลนี้ ซึ่งสะท้อนความสำคัญต่อการแบ่งข้อมูลของต้นไม้ ค่านี้ไม่พิสูจน์ความสัมพันธ์เชิงเหตุและผล

![Training hourly profile](result_plot/training_hourly_profile.png)

## วิธีใช้งาน

แนะนำ Python 3.12 เปิดเทอร์มินัลในโฟลเดอร์ `ML-03-Classification` แล้วใช้คำสั่งตามระบบ

Windows PowerShell ใช้ตัวแปลภาษาจาก virtual environment โดยตรง

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -v
.\.venv\Scripts\python.exe run_proj.py
```

macOS หรือ Linux

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest discover -v
.venv/bin/python run_proj.py
```

ค่าเริ่มต้นใช้ข้อมูลรายชั่วโมงที่เตรียมไว้ใน `data/hourly_uci.csv.gz` จึงไม่ต้องดาวน์โหลดข้อมูลดิบระหว่างการทดลอง การติดตั้งไลบรารียังต้องใช้อินเทอร์เน็ต

ไฟล์นี้สร้างจากข้อมูล UCI โดยลบแถวที่ขาดค่าที่ใช้ หาค่าเฉลี่ยรายชั่วโมง และเก็บชั่วโมงที่มีข้อมูลอย่างน้อย 45 นาที ข้อมูลอยู่ภายใต้ CC BY 4.0 ตามแหล่งอ้างอิงด้านล่าง

หากต้องการอ่านข้อมูลดิบจาก UCI อีกครั้ง ให้ใช้คำสั่งต่อไปนี้ ระบบจะใช้ไฟล์ ZIP ที่แคชไว้หรือดาวน์โหลดเมื่อยังไม่มี

```powershell
.\.venv\Scripts\python.exe run_proj.py --refresh-data
```

บน macOS หรือ Linux ใช้ `.venv/bin/python run_proj.py --refresh-data`

ผลลัพธ์จะถูกเขียนลง `result_csv/`, `result_plot/` และ `model/`

## โครงสร้างไฟล์

- `load_data.py` ดาวน์โหลดและรวมข้อมูลรายชั่วโมง
- `preprocess.py` สร้างคุณลักษณะ แบ่งข้อมูล และกำหนดป้าย
- `decision_tree.py` ฝึก เลือก ประเมิน และบันทึกโมเดล
- `plot_results.py` สร้างผังงานและกราฟ
- `run_proj.py` เรียกกระบวนการทั้งหมด
- `test_preprocess.py` ทดสอบเกณฑ์และการแบ่งข้อมูล
- `result_csv/` เก็บผลประเมินและรายละเอียดการทดลอง
- `model/` เก็บโมเดล baseline และ tuned ในรูปแบบ joblib

## ผลที่คาดว่าจะได้รับและข้อจำกัด

สามารถใช้จัดระดับการใช้ไฟฟ้าของชั่วโมงที่มีข้อมูลมิเตอร์ประกอบ เพื่อสำรวจช่วงที่ใช้ไฟฟ้าสูงและศึกษารูปแบบการใช้ของครัวเรือนตัวอย่าง การทดลองนี้ใช้ข้อมูลของบ้านเดียว คุณลักษณะมิเตอร์ย่อยเกี่ยวข้องกับกำลังไฟฟ้ารวม จึงควรประเมินใหม่กับบ้านอื่นก่อนนำไปใช้จริง โมเดลนี้จำแนกชั่วโมงที่สังเกตแล้ว และยังไม่ได้ทดสอบการพยากรณ์ชั่วโมงถัดไป

## แหล่งข้อมูล

- Hebrail, G. และ Berard, A. [UCI Dataset DOI 10.24432/C58K54](https://doi.org/10.24432/C58K54) เผยแพร่ภายใต้ [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) โครงการนี้ปรับข้อมูลเป็นค่าเฉลี่ยรายชั่วโมงและสร้างป้ายเพิ่มเติม
- [Kaggle mirror](https://www.kaggle.com/datasets/uciml/electric-power-consumption-data-set)
- [Smart Meters in London](https://www.kaggle.com/datasets/jeanmidev/smart-meters-in-london) เป็นอีกชุดข้อมูลที่เกี่ยวข้อง ยังไม่ได้ใช้ในการทดลองนี้
- [scikit-learn DecisionTreeClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeClassifier.html)
