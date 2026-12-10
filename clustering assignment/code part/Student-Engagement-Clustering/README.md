# Student Engagement Profiles Using K-Means Clustering

## Project Description

This project applies **unsupervised machine learning** to group university students into meaningful engagement profiles based on their learning behaviour. Using the **K-Means clustering algorithm**, the system analyses patterns across four key engagement indicators and assigns each student to one of three distinct profiles.

The project is built as part of a university Machine Learning assignment following Chapter Four – Clustering.

---

## Project Objectives

- Apply K-Means clustering to real-world educational data.
- Identify student engagement patterns without prior labelling (unsupervised learning).
- Group students into three profiles: **Consistently Engaged**, **Irregular Participation**, and **Low Platform Activity but Steady Attendance**.
- Visualise the clusters to support interpretation.
- Generate actionable insights to help educators identify students who may need additional support.

---

## Introduction to K-Means Clustering

K-Means is an unsupervised machine learning algorithm that partitions a dataset into **K distinct clusters** based on feature similarity.

**How it works:**
1. Randomly initialise K centroids.
2. Assign each data point to the nearest centroid (Euclidean distance).
3. Recalculate the centroid of each cluster as the mean of its members.
4. Repeat steps 2–3 until centroids no longer change significantly.

**Key properties:**
- Requires the number of clusters K to be specified in advance.
- Uses the **Elbow Method** to identify the optimal K.
- Sensitive to feature scaling → features are standardised before clustering.
- Results are deterministic when a fixed `random_state` is set.

---

## Dataset Description

| Property         | Value                                          |
|------------------|------------------------------------------------|
| File name        | `dataset/student_engagement.csv`              |
| Number of records| 100 synthetic student records                  |
| Data type        | Numerical (no personal identifiers)            |
| Missing values   | None                                           |
| Duplicate IDs    | None                                           |

The dataset was synthetically generated to represent three realistic engagement archetypes. No real student personal information is used.

---

## Features Used

| Column                       | Description                                    | Range        |
|------------------------------|------------------------------------------------|--------------|
| `student_id`                 | Unique student identifier (S001–S100)          | –            |
| `attendance_rate`            | Percentage of classes attended                  | 40% – 100%  |
| `assignment_submission_rate` | Percentage of assignments submitted on time     | 30% – 100%  |
| `platform_sessions_per_week` | Average weekly logins to the learning platform | 1 – 14       |
| `assessment_average`         | Average score across all assessments            | 35% – 100%  |

All four numerical features are used for clustering.

---

## Project Folder Structure

```
Student-Engagement-Clustering/
│
├── dataset/
│   ├── student_engagement.csv      ← Input dataset (100 student records)
│   └── generate_dataset.py         ← Script to regenerate the dataset
│
├── src/
│   └── clustering.py               ← Main K-Means clustering script
│
├── output/
│   ├── elbow_method.png            ← Elbow Method chart
│   ├── student_clusters.png        ← Scatter plot (PCA projection)
│   ├── cluster_distribution.png    ← Bar chart: students per cluster
│   └── cluster_profiles.png        ← Profile comparison chart
│
├── results/
│   └── clustered_students.csv      ← Dataset with cluster labels
│
├── requirements.txt                ← Python dependencies
├── README.md                       ← This file
└── .gitignore
```

---

## Technologies and Libraries

| Library        | Version  | Purpose                                  |
|----------------|----------|------------------------------------------|
| Python         | ≥ 3.9    | Programming language                     |
| pandas         | ≥ 2.0    | Data loading, manipulation, summaries    |
| numpy          | ≥ 1.24   | Numerical operations                     |
| scikit-learn   | ≥ 1.3    | StandardScaler, KMeans, PCA              |
| matplotlib     | ≥ 3.7    | Plotting charts                          |
| seaborn        | ≥ 0.12   | Statistical visualisations               |

---

## Installation Instructions

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/Student-Engagement-Clustering.git
cd Student-Engagement-Clustering
```

### 2. Create and activate a virtual environment (recommended)

**Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

---

## How to Run the Program

Make sure you are in the **project root directory** (`Student-Engagement-Clustering/`).

### Step 1 – (Optional) Regenerate the dataset

```bash
python dataset/generate_dataset.py
```

This recreates `dataset/student_engagement.csv` with fresh synthetic data.

### Step 2 – Run the clustering script

```bash
python src/clustering.py
```

The script will:
- Load and validate the dataset.
- Standardise the features.
- Run the Elbow Method and select K = 3.
- Cluster the students using K-Means.
- Print a full summary report to the console.
- Save four charts to the `output/` folder.
- Save the clustered dataset to `results/clustered_students.csv`.

---

## Explanation of the Clustering Process

```
Raw CSV data
     │
     ▼
Load with pandas → check for missing values and duplicates
     │
     ▼
Select 4 numerical features
     │
     ▼
Standardise with StandardScaler (mean=0, std=1)
     │
     ▼
Elbow Method → confirms K=3 is appropriate
     │
     ▼
KMeans(n_clusters=3, init='k-means++', n_init=10, random_state=42)
     │
     ▼
Assign cluster labels to each student
     │
     ▼
Compute cluster summaries → interpret and name each cluster
     │
     ▼
Generate 4 visualisation charts → save to output/
     │
     ▼
Save clustered_students.csv → results/
```

**Why K = 3?**
The assignment specifies three engagement archetypes. The Elbow Method also shows that the rate of inertia reduction flattens noticeably at K = 3, confirming it as a suitable choice.

**Why StandardScaler?**
`platform_sessions_per_week` is on a different numerical scale (1–14) compared to percentage values (0–100). Without standardisation, K-Means would be dominated by the larger-scale features. Standardising ensures all features contribute equally to the distance calculations.

---

## Results and Visualisations

After running `clustering.py`, the following files are generated:

| File                              | Description                                           |
|-----------------------------------|-------------------------------------------------------|
| `output/elbow_method.png`         | WCSS vs K plot showing the optimal number of clusters |
| `output/student_clusters.png`     | 2D scatter plot of students projected via PCA         |
| `output/cluster_distribution.png` | Bar chart of the number of students in each cluster   |
| `output/cluster_profiles.png`     | Grouped bar chart comparing average feature values    |
| `results/clustered_students.csv`  | Full dataset with assigned cluster numbers and names  |

---

## Interpretation of the Three Student Engagement Profiles

### Profile 1 – Consistently Engaged
- **Attendance rate:** High (≈ 90–99%)
- **Assignment submission:** High (≈ 90–100%)
- **Platform sessions:** Frequent (≈ 7–14 per week)
- **Assessment average:** High (≈ 80–99%)

These students are fully invested in their studies. They attend regularly, submit work on time, and actively use digital learning resources. They are likely to perform well academically and require little additional intervention.

---

### Profile 2 – Irregular Participation
- **Attendance rate:** Low to moderate (≈ 40–80%)
- **Assignment submission:** Inconsistent (≈ 30–80%)
- **Platform sessions:** Variable (≈ 1–10 per week)
- **Assessment average:** Moderate to low (≈ 35–75%)

These students show erratic engagement across all dimensions. The inconsistency may reflect personal, motivational, or situational challenges. Early identification of this group allows educators to intervene with targeted support before academic performance deteriorates significantly.

---

### Profile 3 – Low Platform Activity but Steady Attendance
- **Attendance rate:** Moderate to high (≈ 65–95%)
- **Assignment submission:** Moderate (≈ 50–90%)
- **Platform sessions:** Very low (≈ 1–4 per week)
- **Assessment average:** Moderate (≈ 50–88%)

These students attend class consistently but rarely engage with the online learning platform. They may prefer traditional learning methods or be unaware of digital resources available to them. Introducing guided platform activities or demonstrating resource value could increase their digital engagement.

---

## Important Notes

> **K-Means assigns arbitrary cluster numbers.** The cluster names above are determined by examining the actual average feature values of each group — not by forcing a mapping from number to name. The script automatically ranks and names clusters based on the computed summaries.

> **This system investigates engagement patterns, not causes.** Cluster membership does not permanently label a student or imply a judgement about their ability. The purpose is to support educators in identifying students who may benefit from tailored resources or early intervention.

---

## Conclusion

This project demonstrates how unsupervised machine learning can surface meaningful patterns in student behaviour without requiring labelled data. By clustering students into three engagement profiles, educators gain a data-driven view of their cohort that can inform:

- **Personalised support strategies** for students showing irregular participation.
- **Digital resource promotion** for students with low platform activity.
- **Recognition and challenge** for consistently engaged students.

K-Means clustering is a practical and interpretable tool for educational analytics, particularly when combined with clear visualisations and thoughtful feature selection.

---

## Git and GitHub

```bash
git init
git add .
git commit -m "Add student engagement clustering project"
git branch -M main
git remote add origin YOUR_GITHUB_REPOSITORY_URL
git push -u origin main
```

Replace `YOUR_GITHUB_REPOSITORY_URL` with your actual repository URL from GitHub (e.g. `https://github.com/your-username/Student-Engagement-Clustering.git`).
