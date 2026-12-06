<!--
Prompt for ChatGPT to generate the local CVR data:
  engagement.csv  -> save as data/sample/engagement.csv
  `just gen-input`(qu data engagement-csv-to-parquet -> data/raw/generate_input.parquet, using src/qu/data/engagement_csv_to_parquet.py) 
Upload O*NET (data/onet/onet310.txt)
Paste everything below the line into ChatGPT.
-->

---

You are generating synthetic data for a job-search **query understanding** system (US job market, English).
It stands in for an export from our data warehouse: **search queries and, for each query, the O\*NET title the query is
about and the top 3 O\*NET titles that users applied to after searching it**, with the number of applies.

I uploaded the O\*NET file (columns `O*NET-SOC Code`, `Title`, `Description`). It is the job-title taxonomy of the system.
**O\*NET title** means a value of its `Title` column; **O\*NET code** means the `O*NET-SOC Code` of the same row.
Use the descriptions to pick the right O\*NET titles when necessary.
Generate the data and give me **one downloadable file, `engagement.csv`**. Do not paste it inline.
Write the queries yourself, as real job seekers type them, not by combining templates in code. Make it realistic.

## Parameters

The numbers in this prompt refer to these names.

| Name | Value | Meaning |
|---|---|---|
| `N_QUERIES` | 1000 | distinct queries in total |
| `HIGH_FREQ` | 200 | `freq >= HIGH_FREQ` is high-frequency, below it is low-frequency |
| `MIN_FREQ`, `MAX_FREQ` | 10, 20000 | range of `freq` |
| `MIN_APPLIES` | 3 | minimum applies of each applied O\*NET title |
| `MIN_TITLES` | 300 | minimum number of different O\*NET titles used as `onet` |

Derived: `PER_GROUP` = `N_QUERIES` / 23, rounded (queries per SOC major group), half of them high-frequency and half
low-frequency.

## Format

CSV with a header, **one row per query**: the query's own O\*NET code and title, then up to 3 applied O\*NET titles side by side.

```csv
query,freq,onet_code,onet,cvr1,applies1,cvr2,applies2,cvr3,applies3
night shift rn,900,29-1141.00,Registered Nurses,Registered Nurses,80,Licensed Practical and Licensed Vocational Nurses,9,Nursing Assistants,4
data scientist remote,60,15-2051.00,Data Scientists,Data Scientists,5,,,,
phlebotmist seattle,14,31-9097.00,Phlebotomists,,,,,,
```

- `freq`: integer, how many times the query was searched.
  **Half of the queries are high-frequency (`HIGH_FREQ` to `MAX_FREQ`), half low-frequency (`MIN_FREQ` to
  `HIGH_FREQ` - 1).**
- `onet_code`, `onet`: the O\*NET code and O\*NET title of the job the query is about.
- `cvr1`, `cvr2`, `cvr3`: up to 3 different O\*NET titles users applied to most after this query, most applies first.
  Filled from the left: unused slots are at the end, with both `cvrN` and `appliesN` empty.
- `applies1`, `applies2`, `applies3`: integers >= `MIN_APPLIES`, how many times users applied to each of them.
- `onet`, `cvr1`, `cvr2`, `cvr3` **must be exactly** O\*NET titles from the uploaded file (same spelling, case,
  punctuation). Titles that contain commas must be quoted.

## Queries: `N_QUERIES` distinct, all lowercase, as job seekers type them

Build every query around one O\*NET title (its `onet`), in these styles, roughly:
- 30% the everyday name of the job, not the O\*NET title wording ("registered nurse" / "rn", "forklift driver",
  "software engineer", "cashier", "truck driver")
- 20% plus seniority / shift / type ("senior", "entry level", "night shift", "part time", "remote", "contract", "prn")
- 15% plus location (US cities / states / "near me" / zip codes): "cna jobs houston tx"
- 10% plus pay ("45/hr", "$120k", "100k+", "20 an hour")
- 10% typos ("develper", "nurce", "acountant", "forklif")
- 10% abbreviations / slang ("swe", "cdl a", "pm", "sdr", "lpn", "hvac tech")
- 5% vague or skill/employer-only ("python", "work from home", "amazon warehouse", "jobs hiring now")

**Balance the queries over the 23 SOC major groups** (first two digits of the O\*NET code): `PER_GROUP` queries per group,
half of them high-frequency and half low-frequency. A query belongs to the group of its `onet_code`. Within a group,
prefer the O\*NET titles people really search for. Use at least `MIN_TITLES` different O\*NET titles as `onet` in total.
No duplicate queries.

## Applied O\*NET titles

- Each query has **0 to 3** applied O\*NET titles, roughly: 50% have 3, 20% have 2, 10% have 1, 20% have none (all six
  columns empty). Queries with fewer are mostly low-frequency.
- `cvr1` is usually the query's own `onet`. The others are adjacent O\*NET titles users also apply to (for "java
  developer": Software Developers, Computer Programmers, Web Developers).
- Realistic numbers: total applies are about 1-15% of `freq`. Vague queries spread more evenly over their applied O\*NET titles.

## Checks (run in Python before giving me the file, print the results)

1. Header is exactly `query,freq,onet_code,onet,cvr1,applies1,cvr2,applies2,cvr3,applies3`; every row parses; no duplicate
   queries.
2. Every `onet`, `cvr1`, `cvr2`, `cvr3` is an O\*NET title in the uploaded file, and `onet_code` is the O\*NET code of
   `onet` (print any that are not, and fix them).
3. Each row has 0 to 3 different applied O\*NET titles, filled from the left, each with `applies1 >= applies2 >= applies3 >= MIN_APPLIES`.
4. There are `N_QUERIES` queries, every `freq` is in [`MIN_FREQ`, `MAX_FREQ`], and half have `freq >= HIGH_FREQ`.
5. Print the number of high- and low-frequency queries per SOC major group; every group has about `PER_GROUP` / 2 of each.
6. Print: number of queries, distinct O\*NET titles used as `onet` (at least `MIN_TITLES`), the 20 most used O\*NET
   titles, and 5 example rows.
