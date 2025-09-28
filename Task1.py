# Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
import seaborn as sns

# 1. Load & Explore Dataset

df = pd.read_csv("student_wellbeing_dataset.csv")

print("Shape:", df.shape)
print("\nFirst rows:\n", df.head())
print("\nInfo:")
print(df.info())

print("\nMissing values:\n", df.isnull().sum())
print("\nDuplicate rows:", df.duplicated().sum())
print("\nDuplicate Student_IDs:", df["Student_ID"].duplicated().sum())

print("\nNumeric summary:\n", df.describe(include=[np.number]).T)

# 2. Data Preprocessing & Cleaning

# Standardize column names
df.columns = [c.strip() for c in df.columns]

# Handle missing values
for col in df.select_dtypes(include=[np.number]).columns:
    df[col] = df[col].fillna(df[col].median())

for col in df.select_dtypes(include=['object']).columns:
    mode = df[col].mode()[0]
    df[col] = df[col].fillna(mode)

# Remove duplicates
df = df.drop_duplicates()
df = df.drop_duplicates(subset=['Student_ID'], keep='first')

# Categorical cleaning
df['Extracurricular Activities'] = df['Extracurricular Activities'].astype(str).str.strip().str.title()
df['Stress Level'] = df['Stress Level'].astype(str).str.strip().str.title()

# Encode categorical
df['Extracurricular_Encoded'] = df['Extracurricular Activities'].map({'Yes':1, 'No':0}).fillna(0).astype(int)
df['Stress_Level_Encoded'] = df['Stress Level'].map({'Low':0,'Medium':1,'High':2}).fillna(1).astype(int)

# Save cleaned dataset
df.to_csv("cleaned_student_wellbeing.csv", index=False)
print("\nSaved cleaned dataset as cleaned_student_wellbeing.csv")

# 3. Exploratory Data Analysis

# Scatter plots with regression
def scatter_with_reg(x, y, xlabel, ylabel, title):
    tmp = df[[x,y]].dropna()
    sns.regplot(x=x, y=y, data=tmp, scatter_kws={'alpha':0.5})
    corr = tmp[x].corr(tmp[y])
    plt.title(f"{title}\nCorrelation = {corr:.3f}")
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.grid(True)
    plt.show()

scatter_with_reg('Hours of Study per day','CGPA','Hours of Study','CGPA','Study Hours vs CGPA')
scatter_with_reg('Average Sleep Hours','CGPA','Sleep Hours','CGPA','Sleep vs CGPA')
scatter_with_reg('Daily Screen Time','CGPA','Screen Time','CGPA','Screen Time vs CGPA')

# Boxplots
plt.figure(figsize=(6,4))
sns.boxplot(x='Stress Level', y='CGPA', data=df)
plt.title("CGPA by Stress Level")
plt.show()

plt.figure(figsize=(6,4))
sns.boxplot(x='Extracurricular Activities', y='CGPA', data=df)
plt.title("CGPA by Extracurricular Participation")
plt.show()

# Attendance bins
df['Attendance_Bin'] = pd.cut(df['Attendance Percentage'], bins=[0,60,75,85,95,100], labels=['<60','60-75','75-85','85-95','95-100'])
att_mean = df.groupby('Attendance_Bin')['CGPA'].mean()
att_mean.plot(marker='o')
plt.title("Mean CGPA by Attendance Bins")
plt.xlabel("Attendance % Bin")
plt.ylabel("Mean CGPA")
plt.grid(True)
plt.show()

# Correlation matrix heatmap
plt.figure(figsize=(8,6))
sns.heatmap(df[['Hours of Study per day','Average Sleep Hours','Daily Screen Time',
                'Attendance Percentage','Stress_Level_Encoded','Extracurricular_Encoded','CGPA']].corr(),
            annot=True, cmap="coolwarm", center=0)
plt.title("Correlation Matrix")
plt.show()

# 4. Statistical Tests

# ANOVA across stress levels
anova_groups = [df[df['Stress Level']==lvl]['CGPA'] for lvl in df['Stress Level'].unique()]
f_stat, p_val = stats.f_oneway(*anova_groups)
print(f"ANOVA Stress Levels: F={f_stat:.3f}, p={p_val:.3e}")

# T-test extracurricular vs not
cgpa_yes = df[df['Extracurricular Activities']=='Yes']['CGPA']
cgpa_no = df[df['Extracurricular Activities']=='No']['CGPA']
t_stat, t_p = stats.ttest_ind(cgpa_yes, cgpa_no, equal_var=False)
print(f"T-test Extracurricular Yes vs No: t={t_stat:.3f}, p={t_p:.3e}")

# 5. Insights

print("\n Key Insights ")
print("1. Hours of study have no significant correlation with CGPA.")
print("2. Sleep hours show a very weak negative relationship with CGPA (not significant).")
print("3. Daily screen time has no measurable impact on CGPA.")
print("4. Stress levels do not significantly affect CGPA (ANOVA p>0.05).")
print("5. Extracurricular participation does not significantly change CGPA (t-test p>0.05).")
print("6. Attendance bins show no strong trend in CGPA differences.")
