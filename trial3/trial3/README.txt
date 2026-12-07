News collection + controlled V3 training experiment

1. Open this folder in VS Code. Use your existing news519 environment.
2. Copy the verified ORIGINAL teacher url_train.csv beside these scripts.
3. Run:
conda activate news519
python collect_news.py --base-csv url_train.csv --output-dir collected --per-source 500

500 per source is a TARGET, not a guarantee or course requirement. Default maximum
40 listing/sitemap requests per publisher, minimum 2 seconds between requests.
The crawler respects applicable robots rules for CIS519CourseProject/1.0 and stops
on HTTP 401/403/429. It does not bypass restrictions. It reads publisher listing
HTML and declared sitemaps, not article bodies. Candidate URLs are filtered by
path patterns; manually review a sample in collection_details.csv. Excludes
known video, live, game and topic pages. Not a perfect article validity detector.
If a source returns zero, do not train: inspect collection_log.json.
The same output-dir is overwritten on rerun. Use a new directory for each run.

Outputs:
collected/url_new.csv: new links in the teacher's one-column format.
collected/collection_details.csv: source page, title slug, label, section, time.
collected/collection_log.json: requests, failures and robots checks.
collected/summary.json: totals and section counts.
Do not replace the original url_train.csv with the new file.

4. Check a random sample of URLs for actual articles and reasonable source/topic mix.
5. Run the controlled experiment:
python train_with_new_data.py --csv url_train.csv --extra-csv collected/url_new.csv --output-dir results_added

The original 80/20 split is unchanged. V3 fixed method and C=.1 are unchanged.
New rows matching any base title are excluded. Char-ngram TF-IDF similarity >=.9
against any base title is also excluded. This is a heuristic, NOT a guarantee
against all near duplicates. Exact duplicates within new data are removed;
near duplicates among new rows may remain and should be reviewed.
Equal counts from the two outlets are sampled deterministically for added training.
No new data is added to validation. Both original and augmented models are trained
from scratch. Results: comparison.csv, metrics.json, extra_used.csv, train.csv,
validation.csv, original_model.pt, augmented_model.pt. The better validation model
is also saved as model.pt; ties retain original. Reused validation is not an
unbiased final test. More data is not guaranteed to improve accuracy.

Submit matching model.py, preprocess.py, results_added/model.pt after reviewing
results; do not mix with V1 or ensemble files. This uses the V3 checkpoint layout.
Teacher evaluator (copy eval_project_b.py beside these files):
python eval_project_b.py --model model.py --preprocess preprocess.py --weights results_added/model.pt --csv results_added/validation.csv

Keep collection records and experiment outputs for the report. These scripts
support the required scraping but do not complete your report, exploratory
analysis, dataset publication or video. Training uses sklearn + torch export;
follow your course's framework-notification instructions.
