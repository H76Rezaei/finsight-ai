# Document sources

The PDFs are not committed to the repo. Download them into `data/raw/` with:

```bash
python scripts/download_reports.py
```

The script reads `data/reports.json` and checks each file's SHA-256, so everyone works with the same documents. All links point to the banks' official investor relations sites. The Commerzbank files are served by EQS, Commerzbank's IR hosting provider.

| Company | Report | Year | File name | Pages | Link |
| ------- | ------ | ---- | --------- | ----- | ---- |
| Deutsche Bank | Group annual report (English) | 2024 | `deutsche_bank_2024_annual_report.pdf` | 737 | [PDF](https://investor-relations.db.com/files/documents/other-presentations-and-events/2024/Annual-Report-2024.pdf) |
| Deutsche Bank | Group annual report (English) | 2023 | `deutsche_bank_2023_annual_report.pdf` | 515 | [PDF](https://investor-relations.db.com/files/documents/annual-reports/2024/Annual-Report-2023.pdf) |
| Commerzbank | Group annual report (English) | 2024 | `commerzbank_2024_annual_report.pdf` | 548 | [PDF](https://irpages2.eqs.com/download/companies/commerzbank/Annual%20Reports/Commerzbank_Group_Annual_Report_2024.pdf) |
| Commerzbank | Group annual report (English) | 2023 | `commerzbank_2023_annual_report.pdf` | 428 | [PDF](https://ir-api.eqs.com/media/document/465882c6-f153-48db-bdb0-5e45dba25056/assets/Commerzbank%20Group_Annual%20Report%202023.pdf) |
| ING Groep | Group annual report (English) | 2024 | `ing_2024_annual_report.pdf` | 446 | [PDF](https://ing.com/binaries/content/assets/documents/files/2024-ing-groep-nv-annual-report.pdf) |
| ING Groep | Group annual report (English) | 2023 | `ing_2023_annual_report.pdf` | 401 | [PDF](https://ing.com/binaries/content/assets/documents/files/2023-ing-groep-nv-annual-report.pdf) |
| DZ BANK Group | Group annual report (English) | 2024 | `dz_bank_2024_annual_report.pdf` | 762 | [PDF](https://annualreport.dzbank.com/sites/default/files/2026-03/DZBANK_Group_AR2024.pdf) |
| DZ BANK Group | Group annual report (English) | 2023 | `dz_bank_2023_annual_report.pdf` | 430 | [PDF](https://annualreport.dzbank.com/sites/default/files/2024-03/DZBANK_Group_AR2023.pdf) |
