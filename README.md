# Automated Invoice Processing and Anomaly Detection

Reads invoice PDFs, extracts their fields with OCR, and flags invoices that need review.

## Setup
1. Install Python 3.10+ and Tesseract OCR (add it to PATH).
2. `python -m venv venv` and activate it.
3. `pip install -r requirements.txt opencv-python pytesseract pymupdf rapidfuzz`

## Run (in order)
```
python preprocessing.py     # PDFs -> simulated scans -> clean images
python ocr_engine.py        # Tesseract OCR + line accuracy
python parser.py            # RegEx field extraction -> output/parsed_invoices.csv
python anomaly_detector.py  # rules, duplicates, Z-scores, Isolation Forest -> output/final_invoices.csv
python evaluate.py          # scores vs answer keys + charts
```

## Results
- OCR line accuracy: 91.4% (all errors in invoice numbers)
- Field extraction: 100% except invoice number (47/48)
- Anomaly detection: 20/20 caught, 0 false alarms

See the technical report for details and limitations.
