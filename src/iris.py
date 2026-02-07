import pandas as pd

df = pd.read_csv("data/iris.csv")

print(df.head())
print(df.shape)
print(df.info())
print(df.describe())


import seaborn as sns
import matplotlib.pyplot as plt

sns.countplot(x="species", data=df)
plt.title("Species Count")
plt.show()


df.hist(figsize=(10,8))
plt.show()


plt.figure(figsize=(8,6))
sns.boxplot(x="species", y="petal_length", data=df)
plt.title("Petal Length by Species")
plt.show()


sns.scatterplot(
    x="petal_length",
    y="petal_width",
    hue="species",
    data=df
)
plt.title("Petal Length vs Width")
plt.show()


sns.pairplot(df, hue="species")
plt.show()



plt.figure(figsize=(8,6))
sns.heatmap(df.drop("species", axis=1).corr(), annot=True, cmap="coolwarm")
plt.title("Feature Correlation")
plt.show()



