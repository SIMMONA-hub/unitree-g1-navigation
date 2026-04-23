import csv
import numpy as np
from scipy import stats

# Загрузка данных
rows = list(csv.DictReader(open('experiment_results.csv')))
success = [r for r in rows if r['success'] == 'True']

# Массивы
time  = np.array([float(r['total_time_s']) for r in success])
error = np.array([float(r['stopping_error_m']) for r in success])
det   = np.array([float(r['time_to_detect_box_s']) for r in success])
dist  = np.array([float(r['box_dist_from_start']) 
                  for r in success 
                  if r['box_dist_from_start'] not in ('None', '')])

print("=" * 50)
print("1. NAVIGATION TIME (seconds)")
print("=" * 50)
print(f"  Mean:     {np.mean(time):.2f}")
print(f"  Median:   {np.median(time):.2f}")
print(f"  Std Dev:  {np.std(time):.2f}")
print(f"  Variance: {np.var(time):.2f}")
print(f"  Min:      {np.min(time):.2f}")
print(f"  Max:      {np.max(time):.2f}")

print()
print("=" * 50)
print("2. STOPPING ERROR (meters)")
print("=" * 50)
print(f"  Mean:     {np.mean(error):.4f}")
print(f"  Median:   {np.median(error):.4f}")
print(f"  Std Dev:  {np.std(error):.4f}")
print(f"  Variance: {np.var(error):.6f}")
print(f"  Min:      {np.min(error):.4f}")
print(f"  Max:      {np.max(error):.4f}")

print()
print("=" * 50)
print("3. DETECTION TIME (seconds)")
print("=" * 50)
print(f"  Mean:     {np.mean(det):.2f}")
print(f"  Median:   {np.median(det):.2f}")
print(f"  Std Dev:  {np.std(det):.2f}")
print(f"  Variance: {np.var(det):.4f}")

print()
print("=" * 50)
print("4. CORRELATION: Distance vs Time")
print("=" * 50)
r, p = stats.pearsonr(dist[:len(time)], time)
print(f"  Pearson r = {r:.3f}")
print(f"  p-value   = {p:.4f}")
if p < 0.05:
    print(f"  Result: SIGNIFICANT correlation (p < 0.05)")
    if r > 0.7:
        print(f"  Strength: STRONG positive correlation")
    elif r > 0.4:
        print(f"  Strength: MODERATE positive correlation")
    else:
        print(f"  Strength: WEAK positive correlation")
else:
    print(f"  Result: No significant correlation")

print()
print("=" * 50)
print("5. T-TEST: Stopping error vs threshold 0.05m")
print("=" * 50)
t, p2 = stats.ttest_1samp(error, 0.05)
print(f"  t-statistic = {t:.3f}")
print(f"  p-value     = {p2:.6f}")
if p2 < 0.05:
    print(f"  Result: Stopping error is SIGNIFICANTLY less than 0.05m")

print()
print("=" * 50)
print("6. SUCCESS RATE")
print("=" * 50)
total = len(rows)
succ  = len(success)
print(f"  Success Rate = {succ}/{total} = {succ/total*100:.1f}%")
print(f"  Failure Rate = {(total-succ)/total*100:.1f}%")
print(f"  Stopping Accuracy = {(1 - np.mean(error)/0.5)*100:.1f}%")