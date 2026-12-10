"""
generate_dataset.py
-------------------
Generates a synthetic student engagement dataset with 100 records.
Run this script once to produce student_engagement.csv inside the dataset/ folder.
"""

import numpy as np
import pandas as pd

np.random.seed(42)

# ── Helper: clip values to valid range ────────────────────────────────────────
def clip(arr, lo, hi):
    return np.clip(arr, lo, hi)


n_total = 150

# ── Cluster A: Consistently Engaged (≈52 students) ────────────────────────────
n_a = 52
att_a   = clip(np.random.normal(92, 4,  n_a), 80, 100)
sub_a   = clip(np.random.normal(94, 3,  n_a), 83, 100)
sess_a  = clip(np.random.normal(9,  1.5, n_a), 6,  14)
asmt_a  = clip(np.random.normal(85, 6,  n_a), 70, 100)

# ── Cluster B: Irregular Participation (≈53 students) ─────────────────────────
n_b = 53
att_b   = clip(np.random.normal(65, 10, n_b), 40, 85)
sub_b   = clip(np.random.normal(60, 12, n_b), 30, 85)
sess_b  = clip(np.random.normal(5,  2,  n_b), 1,  10)
asmt_b  = clip(np.random.normal(60, 10, n_b), 35, 80)

# ── Cluster C: Low Platform Activity but Steady Attendance (≈45 students) ─────
n_c = 45
att_c   = clip(np.random.normal(80, 5,  n_c), 65, 95)
sub_c   = clip(np.random.normal(70, 8,  n_c), 50, 90)
sess_c  = clip(np.random.normal(2,  0.8, n_c), 1,  4)
asmt_c  = clip(np.random.normal(72, 8,  n_c), 50, 90)

# ── Combine all groups ─────────────────────────────────────────────────────────
attendance_rate            = np.concatenate([att_a, att_b, att_c])
assignment_submission_rate = np.concatenate([sub_a, sub_b, sub_c])
platform_sessions_per_week = np.concatenate([sess_a, sess_b, sess_c])
assessment_average         = np.concatenate([asmt_a, asmt_b, asmt_c])

# Shuffle rows so clusters are not ordered in the file
indices = np.random.permutation(n_total)
attendance_rate            = attendance_rate[indices]
assignment_submission_rate = assignment_submission_rate[indices]
platform_sessions_per_week = platform_sessions_per_week[indices]
assessment_average         = assessment_average[indices]

student_ids = [f"S{str(i+1).zfill(3)}" for i in range(n_total)]

df = pd.DataFrame({
    "student_id":                 student_ids,
    "attendance_rate":            np.round(attendance_rate, 1),
    "assignment_submission_rate": np.round(assignment_submission_rate, 1),
    "platform_sessions_per_week": np.round(platform_sessions_per_week, 1),
    "assessment_average":         np.round(assessment_average, 1),
})

# ── Validation ─────────────────────────────────────────────────────────────────
assert df["student_id"].nunique() == n_total,  "Duplicate student IDs found!"
assert df.isnull().sum().sum() == 0,           "Missing values found!"

output_path = "dataset/student_engagement.csv"
df.to_csv(output_path, index=False)

print(f"Dataset saved to '{output_path}'")
print(f"Shape: {df.shape}")
print(df.describe().round(2))
