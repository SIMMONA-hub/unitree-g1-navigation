import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import csv
import numpy as np

rows = list(csv.DictReader(open('experiment_results.csv')))
success = [r for r in rows if r['success'] == 'True']

trial_ids = [int(r['trial_id']) for r in success]
time  = [float(r['total_time_s']) for r in success]
error = [float(r['stopping_error_m']) for r in success]
det   = [float(r['time_to_detect_box_s']) for r in success]
dist  = [float(r['box_dist_from_start']) for r in success if r['box_dist_from_start'] not in ('None','')]

fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle('Unitree G1 Navigation — Experiment Results', fontsize=16, fontweight='bold')

axes[0,0].bar(trial_ids, time, color='steelblue', edgecolor='black', alpha=0.8)
axes[0,0].axhline(y=np.mean(time), color='red', linestyle='--', linewidth=2, label=f'Mean = {np.mean(time):.1f}s')
axes[0,0].set_xlabel('Trial ID')
axes[0,0].set_ylabel('Time (seconds)')
axes[0,0].set_title('Navigation Time per Trial')
axes[0,0].legend()
axes[0,0].grid(axis='y', alpha=0.3)

axes[0,1].bar(trial_ids, error, color='orange', edgecolor='black', alpha=0.8)
axes[0,1].axhline(y=np.mean(error), color='red', linestyle='--', linewidth=2, label=f'Mean = {np.mean(error):.4f}m')
axes[0,1].axhline(y=0.05, color='darkred', linestyle='-', linewidth=1.5, label='Threshold = 0.05m')
axes[0,1].set_xlabel('Trial ID')
axes[0,1].set_ylabel('Error (meters)')
axes[0,1].set_title('Stopping Error per Trial')
axes[0,1].legend()
axes[0,1].grid(axis='y', alpha=0.3)

axes[0,2].bar(trial_ids, det, color='green', edgecolor='black', alpha=0.8)
axes[0,2].axhline(y=np.mean(det), color='red', linestyle='--', linewidth=2, label=f'Mean = {np.mean(det):.2f}s')
axes[0,2].set_xlabel('Trial ID')
axes[0,2].set_ylabel('Time (seconds)')
axes[0,2].set_title('Detection Time per Trial')
axes[0,2].legend()
axes[0,2].grid(axis='y', alpha=0.3)

axes[1,0].scatter(dist, time[:len(dist)], color='purple', s=80, edgecolor='black', alpha=0.8)
m, b = np.polyfit(dist, time[:len(dist)], 1)
x_line = np.linspace(min(dist), max(dist), 100)
axes[1,0].plot(x_line, m*x_line+b, color='red', linestyle='--', linewidth=2, label='Trend (r=0.356)')
axes[1,0].set_xlabel('Box Distance (m)')
axes[1,0].set_ylabel('Navigation Time (s)')
axes[1,0].set_title('Distance vs Navigation Time')
axes[1,0].legend()
axes[1,0].grid(alpha=0.3)

axes[1,1].pie([23, 1], labels=['Success (95.8%)', 'Failed (4.2%)'],
              colors=['#2ecc71', '#e74c3c'], autopct='%1.1f%%', startangle=90)
axes[1,1].set_title('Task Success Rate (24 trials)')

axes[1,2].hist(time, bins=8, color='steelblue', edgecolor='black', alpha=0.8)
axes[1,2].axvline(x=np.mean(time), color='red', linestyle='--', linewidth=2, label=f'Mean = {np.mean(time):.1f}s')
axes[1,2].axvline(x=np.median(time), color='orange', linestyle='--', linewidth=2, label=f'Median = {np.median(time):.1f}s')
axes[1,2].set_xlabel('Navigation Time (s)')
axes[1,2].set_ylabel('Frequency')
axes[1,2].set_title('Distribution of Navigation Times')
axes[1,2].legend()
axes[1,2].grid(alpha=0.3)

plt.tight_layout()
plt.savefig('experiment_graphs.png', dpi=150, bbox_inches='tight')
print("Saved: experiment_graphs.png") 