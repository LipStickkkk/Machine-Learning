# ML-04-KNN: การจำแนกระดับการใช้ไฟฟ้าภายในครัวเรือน

โครงงานนี้สร้างโมเดล **K-Nearest Neighbors (KNN)** เพื่อจำแนกการใช้ไฟฟ้ารายชั่วโมงออกเป็น 4 ระดับ: ต่ำ, ปานกลางค่อนไปต่ำ, ปานกลางค่อนไปสูง และสูง ใช้ชุดข้อมูล [Electric Power Consumption จาก Kaggle](https://www.kaggle.com/datasets/uciml/electric-power-consumption-data-set) ซึ่งบันทึกการใช้ไฟฟ้าของบ้านหนึ่งหลังในประเทศฝรั่งเศสทุกหนึ่งนาที

## ผังงาน

![ผังงานการจำแนกด้วย KNN](figures/workflow.png)

## ข้อมูลนำเข้าและการเตรียมข้อมูล

- อินพุตดิบเป็นไฟล์ `household_power_consumption.txt` คั่นคอลัมน์ด้วย `;` มีวันที่ เวลา และค่าการวัดไฟฟ้า
- แปลง `?` และช่องว่างเป็นค่าว่าง แปลงตัวเลขและวันเวลา แล้วเรียงข้อมูลตามเวลา
- รวมค่าราย 1 นาทีเป็นค่าเฉลี่ยรายชั่วโมง เก็บชั่วโมงที่มีค่า `Global_active_power` อย่างน้อย 45 นาที
- แบ่งข้อมูลตามลำดับเวลาเป็น train 60%, validation 20% และ test 20%
- สร้างป้ายกำกับ 4 ระดับจากควอนไทล์ 25%, 50% และ 75% ของ `Global_active_power` ในชุดฝึกเท่านั้น
- ใช้ `Global_reactive_power`, `Voltage`, `Sub_metering_1` ถึง `Sub_metering_3` และตัวแปรเวลาแบบ sine/cosine เป็นฟีเจอร์ ส่วน `Global_active_power` ใช้กำหนดคลาสและไม่ส่งเข้าโมเดล
- เติมค่าที่หายด้วยมัธยฐานและทำ StandardScaler โดย fit กับข้อมูลฝึกเท่านั้น

## กระบวนการเรียนรู้และประเมินผล

ทดสอบจำนวนเพื่อนบ้าน K = 3, 7, 13, 19 และ 29 ใช้ระยะทาง Euclidean และโหวตแบบน้ำหนักเท่ากัน เลือก K ที่ได้ macro-F1 สูงสุดบน validation จากนั้นประเมินโมเดลที่เลือกกับ test ซึ่งเป็นช่วงเวลาท้ายที่ยังไม่ใช้เลือกโมเดล

รายงาน Accuracy, macro precision, macro recall, macro-F1, precision/recall/F1 รายคลาส และ confusion matrix การแบ่งตามเวลาช่วยให้การประเมินใกล้กับการนำไปใช้กับข้อมูลช่วงถัดไปมากกว่าการสุ่มระเบียนจากทุกช่วงเวลา

## วิธีใช้งาน

ต้องใช้ Python 3.10 ขึ้นไป ดาวน์โหลดชุดข้อมูลจาก [Kaggle](https://www.kaggle.com/datasets/uciml/electric-power-consumption-data-set) ก่อน แล้วสร้างและเปิดใช้งาน virtual environment จากโฟลเดอร์ `ML-04-KNN`:

```bash
python -m venv .venv
python -m pip install -r requirements.txt
```

รันโดยระบุพาธไฟล์ TXT หรือ ZIP ที่ดาวน์โหลดไว้:

```bash
python main.py --data path/to/household_power_consumption.txt
```

หรือใช้ไฟล์ ZIP:

```bash
python main.py --data path/to/household_power_consumption.zip
```

ZIP ต้องมี `household_power_consumption.txt` อยู่ภายใน ชุดข้อมูลไม่ได้เก็บใน repository เพราะไฟล์มีขนาดใหญ่และเป็นข้อมูลจากแหล่งภายนอก

## โครงสร้างโฟลเดอร์

```text
ML-04-KNN/
|-- README.md
|-- main.py              # เรียกขั้นตอนและบันทึกผล
|-- power_data.py        # อ่านและเตรียมข้อมูลรายชั่วโมง
|-- knn_model.py         # สร้างคลาส ฝึก KNN และประเมินผล
|-- visualize.py         # สร้างผังงานและกราฟ
|-- requirements.txt
|-- .gitignore
|-- figures/             # รูปผังงานและกราฟ
`-- results/             # ผลทดลอง CSV
```

## ผลการทดลอง

จากการรันกับชุดข้อมูลนี้ ค่า K ที่เลือกได้คือ **19** ประเมินจากข้อมูล test จำนวน 6,831 ชั่วโมง

| ตัวชี้วัดบนชุดทดสอบ | ผล |
| --- | ---: |
| Accuracy | 62.57% |
| Macro precision | 63.86% |
| Macro recall | 66.08% |
| Macro-F1 | 62.68% |

จุดแบ่งระดับจากชุดฝึกคือ 0.321, 0.823 และ 1.649 kW คลาสต่ำมี F1 ต่ำที่สุดที่ 46.09% ผลชี้ว่าคลาสบางระดับมีรูปแบบการวัดที่ใกล้เคียงกัน คะแนนนี้เป็นผลของบ้านหนึ่งหลังและการแบ่งข้อมูลครั้งนี้ ไม่ได้ยืนยันว่าโมเดลจะได้ผลเท่ากันกับบ้านอื่น

ไฟล์ `results/summary.csv` มีคะแนนรวมและจุดแบ่งคลาส, `results/validation_k_scores.csv` มีผลทดลอง K แต่ละค่า, `results/per_class_metrics.csv` มีผลรายคลาส, `results/confusion_matrix.csv` มีจำนวนทำนายถูก/ผิด และ `results/test_predictions.csv` มีค่าจริงกับค่าที่โมเดลทำนาย
