import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df = sns.load_dataset("iris")

print("Dataset Shape:", df.shape)
print("\nFirst 5 Rows:\n", df.head())
print("\nSummary Statistics:\n", df.describe())

df['sepal_length'].hist(bins=20, color='skyblue', edgecolor='black')
plt.title("Sepal Length Distribution")
plt.xlabel("Sepal Length")
plt.ylabel("Frequency")
plt.show()

sns.scatterplot(x="sepal_length", y="sepal_width", hue="species", data=df)
plt.title("Sepal Length vs Sepal Width")
plt.show()

df.groupby("species").mean().plot(kind="bar")
plt.title("Mean Feature Values by Species")
plt.ylabel("Mean Value")
plt.show()

print("\nObservations:")
print("- The dataset contains measurements of iris flowers (sepal & petal dimensions).")
print("- There are 3 species: setosa, versicolor, virginica.")
print("- Sepal length shows a normal-like distribution.")
print("- Scatter plot shows clear separation between species based on features.")