import csv
import os
import statistics

CSV_FILE = os.path.expanduser("~/experiment_results.csv")

def analyze():
    if not os.path.exists(CSV_FILE):
        print(f"No data file found at {CSV_FILE}")
        print("Run navigate_to_box.py first to collect data.")
        return

    results = []
    with open(CSV_FILE, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            results.append(row)

    if not results:
        print("No trials found in CSV.")
        return

    total      = len(results)
    successful = [r for r in results if r['success'] == 'True']
    failed     = [r for r in results if r['success'] == 'False']

    print("\n" + "="*55)
    print("       EXPERIMENT RESULTS ANALYSIS")
    print("="*55)
    print(f"Total trials:        {total}")
    print(f"Successful:          {len(successful)}")
    print(f"Failed:              {len(failed)}")

    # 1) Success rate
    success_rate = (len(successful) / total) * 100
    print(f"\n1) SUCCESS RATE:     {success_rate:.1f}%")

    if successful:
        # 2) Average detection time
        detect_times = [float(r['time_to_detect_box_s'])
                        for r in successful if r['time_to_detect_box_s'] not in ('None', '')]
        if detect_times:
            print(f"\n2) DETECTION TIME:")
            print(f"   Average:         {statistics.mean(detect_times):.2f} s")
            print(f"   Min:             {min(detect_times):.2f} s")
            print(f"   Max:             {max(detect_times):.2f} s")
            if len(detect_times) > 1:
                print(f"   Std dev:         {statistics.stdev(detect_times):.2f} s")

        # 3) Average total time
        total_times = [float(r['total_time_s'])
                       for r in successful if r['total_time_s'] not in ('None', '')]
        if total_times:
            print(f"\n3) TOTAL TIME TO REACH BOX:")
            print(f"   Average:         {statistics.mean(total_times):.2f} s")
            print(f"   Min:             {min(total_times):.2f} s")
            print(f"   Max:             {max(total_times):.2f} s")
            if len(total_times) > 1:
                print(f"   Std dev:         {statistics.stdev(total_times):.2f} s")

        # 4) Stopping error
        stop_errors = [float(r['stopping_error_m'])
                       for r in successful if r['stopping_error_m'] not in ('None', '')]
        if stop_errors:
            print(f"\n4) STOPPING ERROR (distance from 0.5m):")
            print(f"   Average:         {statistics.mean(stop_errors):.3f} m")
            print(f"   Min:             {min(stop_errors):.3f} m")
            print(f"   Max:             {max(stop_errors):.3f} m")
            if len(stop_errors) > 1:
                print(f"   Std dev:         {statistics.stdev(stop_errors):.3f} m")

        # 5) Detection lost
        lost_counts = [int(r['detection_lost_count']) for r in successful]
        print(f"\n5) DETECTION RELIABILITY:")
        print(f"   Avg lost events: {statistics.mean(lost_counts):.1f} per trial")
        print(f"   Total lost:      {sum(lost_counts)}")

        # 6) Dodge maneuvers
        dodge_counts = [int(r['dodge_count']) for r in successful]
        print(f"\n6) OBSTACLE AVOIDANCE:")
        print(f"   Avg dodges:      {statistics.mean(dodge_counts):.1f} per trial")

    # 7) Failure analysis
    if failed:
        print(f"\n7) FAILURE ANALYSIS ({len(failed)} failed trials):")
        reasons = {}
        for r in failed:
            reason = r['failure_reason']
            reasons[reason] = reasons.get(reason, 0) + 1
        for reason, count in reasons.items():
            print(f"   {reason}: {count} time(s)")

    # 8) Per-trial table
    print(f"\n{'='*55}")
    print("PER-TRIAL SUMMARY TABLE:")
    print(f"{'Trial':>5} | {'Success':>7} | {'Detect(s)':>9} | {'Total(s)':>8} | {'Dist(m)':>7} | {'Error(m)':>8}")
    print("-"*55)
    for r in results:
        detect = r['time_to_detect_box_s'] if r['time_to_detect_box_s'] != 'None' else 'N/A'
        total_t = r['total_time_s'] if r['total_time_s'] != 'None' else 'N/A'
        dist = r['final_distance_m'] if r['final_distance_m'] != 'None' else 'N/A'
        err = r['stopping_error_m'] if r['stopping_error_m'] != 'None' else 'N/A'
        print(f"{r['trial_id']:>5} | {r['success']:>7} | {detect:>9} | {total_t:>8} | {dist:>7} | {err:>8}")

    print("="*55)
    print(f"Data source: {CSV_FILE}")
    print("="*55 + "\n")


if __name__ == "__main__":
    analyze()