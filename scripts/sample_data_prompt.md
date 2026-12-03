<!--
Prompt for ChatGPT (with code execution / file download) to generate the local CVR data:
  cvr.csv  -> save as data/sample/cvr.csv, then `just gen-input`
              (qu data cvr-csv-to-parquet -> data/raw/generate_input.parquet; format: src/qu/data/cvr_csv_to_parquet.py)
Upload O*NET "Occupation Data" (O*NET 31.0, the ~1000 occupation titles) together with this prompt; optionally also
"Sample of Reported Titles" for more realistic queries.
The taxonomy is not generated here: `just taxonomy` builds it from the same O*NET files.
Paste everything below the line into ChatGPT.
-->

---

You are generating synthetic data for a job-search **query understanding** system (US job market, English).
It stands in for an export from our data warehouse: **search queries and, for each query, the job titles that users
converted on (applied to) after searching it**, with the conversion numbers.

I uploaded the O*NET occupation list (O*NET-SOC Code, Title). It is the job-title taxonomy of the system.
Use Python (code execution) to build the data and give me **one downloadable file, `cvr.csv`**. Do not paste it inline.
Make it realistic and deterministic (`random.seed(42)`).

## Format

CSV with a header, long format, one row per (query, title):

```csv
query,title,clicks,applies,cvr
night shift rn,Registered Nurses,400,80,0.2
night shift rn,Licensed Practical and Licensed Vocational Nurses,60,9,0.15
```

- `title`: **must be exactly** an O*NET `Title` from the uploaded file (same spelling, case, punctuation).
- `clicks`, `applies`: integers, `clicks >= 1`, `clicks >= applies >= 0`.
- `cvr`: `applies / clicks`, rounded to 4 decimals.

## Queries: about 1000 distinct, all lowercase, as job seekers type them

Build every query around an O*NET occupation (the one it mostly converts on), in these styles, roughly:
- 30% the everyday name of the job, not the O*NET wording ("registered nurse" / "rn", "forklift driver",
  "software engineer", "cashier", "truck driver"); if the reported-titles file is uploaded, draw names from it
- 20% plus seniority / shift / type ("senior", "entry level", "night shift", "part time", "remote", "contract", "prn")
- 15% plus location (US cities / states / "near me" / zip codes): "cna jobs houston tx"
- 10% plus pay ("45/hr", "$120k", "100k+", "20 an hour")
- 10% typos ("develper", "nurce", "acountant", "forklif")
- 10% abbreviations / slang ("swe", "cdl a", "pm", "sdr", "lpn", "hvac tech")
- 5% vague or skill/employer-only ("python", "work from home", "amazon warehouse", "jobs hiring now")

Cover the occupations the way real job search volume does: many queries for high-volume jobs (nursing and other
healthcare, warehouse / material moving, driving, retail and cashiers, food service, customer service, admin,
software, skilled trades), few or none for rare occupations. Use at least 300 different O*NET titles in total.
No duplicate queries.

## Titles per query: 2-8, about 5000 rows in total

- The occupation the query is about gets the most applies and usually the highest cvr.
- Add adjacent occupations users also apply to (for "java developer": Software Developers, Computer Programmers,
  Web Developers; for "cna": Nursing Assistants, Home Health Aides, Orderlies).
- About 10% of rows are noise: an unrelated title with few clicks and 0-1 applies.
- **Every query has at least one row with applies > 0.** Some rows (not all) may have applies = 0.
- Realistic numbers: apply/click about 2-25%. Popular queries have clicks in the hundreds or thousands; long-tail
  queries have clicks in the tens. Vague queries spread over more titles with lower cvr.

## Checks (run in Python before giving me the file, print the results)

1. Header is exactly `query,title,clicks,applies,cvr`; every row parses; no duplicate (query, title) pairs.
2. Every `title` is in the uploaded O*NET `Title` column (print any that are not, and fix them).
3. `clicks >= applies >= 0` and `cvr == round(applies / clicks, 4)` on every row.
4. Every query has total applies > 0.
5. Print: number of distinct queries, rows, distinct titles used, the 20 most used titles,
   and 5 example queries with their titles sorted by cvr.
