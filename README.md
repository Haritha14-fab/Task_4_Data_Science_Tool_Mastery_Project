# Task 4 — Data Science Tool Mastery Project

An evidence-led, reproducible analysis of two portfolio datasets using Python, Jupyter, NumPy, pandas, Matplotlib and Seaborn. The project includes the evaluator-ready Word report, the source CSV files, analysis code, generated tables and figures.

## Findings at a glance

| Dataset | Checks and results |
| --- | --- |
| Iris measurements | 150 rows, four numeric measurements and three species labels; 50 rows per species; no missing cells; one exact duplicate row. Pearson correlation between petal length and width is **0.963**. |
| Synthetic sales practice data | 602 input rows, two repeated order IDs and eight missing region values. The documented cleaning rule leaves 600 rows, fills missing regions as `Unknown`, and recalculated revenue matches the stored field for each retained row. Total recalculated revenue is **138,955 dataset units**; the source specifies no currency. |

The repository titled `Real-World-Online-Retail-Analysis` contains Iris measurements, not retail transactions. This project names and interprets that dataset accurately. Sales results come from a separate synthetic practice file and are not company performance data.

## Run the analysis

Python 3.10 or later is recommended.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python src/analyze.py
jupyter notebook notebooks/task4_analysis.ipynb
```

The script reads the two CSVs under `data/`, recalculates the statistics, writes CSV tables to `outputs/tables/`, and saves five charts to `outputs/figures/`. The notebook calls the same analysis functions so its calculations follow the script.

## Project structure

```text
data/
  iris_dataset.csv
  synthetic_sales_sample.csv
notebooks/
  task4_analysis.ipynb
outputs/
  figures/       Reproducible charts
  tables/        Reproducible statistics and audit summaries
report/
  Task_4_Data_Science_Tool_Mastery_Report.docx
  Submission_Description.txt
src/
  analyze.py
requirements.txt
```

## Method

### Iris

- Check shape, missing values and exact duplicate rows.
- Calculate overall descriptive statistics, species counts, group means and sample standard deviations, quartiles and Pearson correlations.
- Use class counts, a petal-measurement scatter plot, a sepal-length box plot and a correlation heatmap to inspect the data.
- Keep the duplicate visible in the quality audit; do not silently remove it from the descriptive analysis.

### Synthetic sales

- Count repeated `Order_ID` values and missing values before cleaning.
- For this practice file, retain the first row per repeated order ID and label missing regions `Unknown`. This assumes each ID should identify one transaction; confirm that rule before applying it to real line-item data.
- Recalculate revenue as `Quantity × Unit_Price`, compare it with the stored revenue field, and summarize totals by product, region and month.
- Use the 1.5 × IQR upper fence to flag high values for review. The analysis does not automatically delete those observations.

All calculations are limited to the committed files included here. Correlation does not establish causation; the sales file is synthetic and has no specified currency; and neither dataset supports claims about real retail operations.

## Evidence and sources

- Iris CSV examined: [Real-World-Online-Retail-Analysis/data/iris_dataset.csv](https://github.com/Haritha14-fab/Real-World-Online-Retail-Analysis/blob/main/data/iris_dataset.csv)
- Synthetic sales CSV examined: [Hands-On-Data-Lab/data/raw/sales_sample.csv](https://github.com/Haritha14-fab/Hands-On-Data-Lab/blob/main/data/raw/sales_sample.csv)
- Iris dataset record: [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/53/iris)
- Tool references: [Python](https://docs.python.org/3/tutorial/), [Jupyter](https://docs.jupyter.org/en/latest/), [NumPy](https://numpy.org/doc/stable/user/quickstart.html), [pandas](https://pandas.pydata.org/docs/getting_started/intro_tutorials/index.html), [Matplotlib](https://matplotlib.org/stable/users/index.html), [Seaborn](https://seaborn.pydata.org/tutorial.html), and [GitHub Docs](https://docs.github.com/en/get-started/using-git/about-git).

The report records the fuller calculations, chart interpretations, worked examples, limitations and references. Reproduce its tables and figures with the command above.
