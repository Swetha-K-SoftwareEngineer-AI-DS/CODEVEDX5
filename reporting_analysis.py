import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv('../data/titanic.csv')

# Display first 5 rows
print(df.head())

# Dataset information
print(df.info())

# Statistical summary
print(df.describe())

# Age distribution
plt.figure(figsize=(6,4))
plt.hist(df['Age'].dropna())
plt.xlabel('Age')
plt.ylabel('Frequency')
plt.title('Age Distribution')
plt.savefig('../images/age_distribution.png')
plt.show()

# Gender count plot
sns.countplot(x='Sex', data=df)
plt.title('Gender Distribution')
plt.savefig('../images/gender_count.png')
plt.show()

# Survival count plot
sns.countplot(x='Survived', data=df)
plt.title('Survival Count')
plt.savefig('../images/survival_count.png')
plt.show()

# Passenger class plot
sns.countplot(x='Pclass', data=df)
plt.title('Passenger Class Distribution')
plt.savefig('../images/passenger_class_distribution.png')
plt.show()