# 🌧️ Will It Rain Tomorrow?
### Rainfall Prediction Using Machine Learning and PyTorch

**A practical binary classification project using Australian weather data.**

## 🌟 Project overview

Can we use today's weather conditions to predict whether it will rain tomorrow?

This project explores that question using historical observations from the **Australian Weather Dataset (`weatherAUS.csv`)**. I built a complete machine learning workflow: exploring the data, preparing the features, training four classification models, and comparing their performance on unseen observations.

The main idea is not just to obtain a high accuracy score. It is also to **understand the data, identify useful weather patterns, and evaluate how reliably the models detect rainy days**.

## 🎯 Objective

Predict the value of **`RainTomorrow`**:
- **0 — No rain tomorrow**
- **1 — Rain tomorrow**

This is a supervised **binary classification** problem.

## 📊 Dataset

- **145,460 observations** and **23 original columns**
- Weather variables include temperature, humidity, pressure, rainfall, sunshine, wind speed and direction, and location
- **142,193 observations** remain after removing rows without a known target
- The target classes are imbalanced: **110,316 “No”** and **31,877 “Yes”** before removing missing target entries (with **3,267 unknown**)

**Dataset:** Australian Weather / Rain in Australia (`weatherAUS.csv`). The raw CSV is not included in this repository; place it alongside the notebook before running it.

## 🧹 Data preparation

1. Explored data types, descriptive statistics, missing values and relationships between weather variables.
2. Removed rows where the target `RainTomorrow` was unknown.
3. Split the labeled data into **60% training**, **20% validation**, and **20% test** sets, using stratification.
4. Filled missing numerical values with the **training median** and categorical values with the **training mode**.
5. Used **One-Hot Encoding** for categorical features and aligned validation and test columns with the training columns.
6. Applied **StandardScaler** to numerical features, fitting it on the training data only to avoid data leakage.

After preprocessing, the models use **116 input features**.

| Dataset split | Observations |
|---|---:|
| Training | 85,315 |
| Validation | 28,439 |
| Test | 28,439 |

## 🤖 Models compared

| Model | Configuration / main idea |
|---|---|
| Logistic Regression | Linear classifier with a sigmoid-based probability model |
| Decision Tree | Decision rules, maximum depth of 10 |
| Random Forest | Ensemble of 80 trees, maximum depth of 15 |
| PyTorch Neural Network | Multilayer perceptron: **116 → 32 → 16 → 1**, ReLU activations |

The neural network was trained for **10 epochs** with **batch size 256**, **Adam** (`lr=0.001`) and **BCEWithLogitsLoss**.

## 📈 Validation results

Each model was evaluated on the **same validation set**.

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.850 | 0.736 | 0.514 | 0.606 |
| Decision Tree | 0.839 | 0.703 | 0.489 | 0.577 |
| Random Forest | 0.852 | 0.793 | 0.460 | 0.582 |
| **PyTorch Neural Network** | **0.862** | 0.747 | **0.581** | **0.653** |

**Selected model: PyTorch Neural Network**, because it achieved the highest **validation F1-score (0.653)**.

I focused on F1-score because rainy days are less frequent than non-rainy days. A high accuracy score by itself could hide poor detection of rainy days.

## ✅ Final test results

After selecting the model using validation data, I evaluated the PyTorch network on the held-out test set.

| Metric | Test result |
|---|---:|
| **Accuracy** | **86.3%** |
| Precision — Rain | 75.3% |
| Recall — Rain | 57.6% |
| F1-score — Rain | 0.653 |

The model performs well overall, but it still misses some actual rainy days. Its **57.6% recall for Rain** is an important limitation and a possible area for improvement.

## 🔎 Understanding the predictions

- **Learning curves:** training loss decreased from **0.4001** to **0.3145**, while validation loss decreased from **0.3480** to **0.3202** over 10 epochs.
- **Confusion matrix:** shows correct predictions, false alarms, and rainy days the model failed to detect.
- **Feature importance:** the Random Forest analysis identified **`Humidity3pm`** as its most influential feature (importance **0.196**), followed by sunshine, afternoon pressure, and rainfall. These importance scores describe the **Random Forest**, not the neural network, and do not establish causality.

## 🛠️ Tools and libraries

**Python**, **Jupyter Notebook / Google Colab**, **Pandas**, **NumPy**, **Matplotlib**, **Seaborn**, **Scikit-learn** and **PyTorch**.

## ▶️ How to run the project

1. Download or clone this repository.
2. Obtain the Australian weather dataset and place **`weatherAUS.csv`** in the notebook's working directory.
3. Open the rainfall prediction `.ipynb` notebook in Jupyter Notebook or Google Colab.
4. Run the cells from top to bottom. Install the libraries listed above if your environment does not already have them.

For Google Colab, upload `weatherAUS.csv` to the runtime before running the data-loading cell.

## 🚀 Possible improvements

- Tune hyperparameters and compare additional architectures.
- Address class imbalance and explore different classification thresholds.
- Test performance using chronological splits to better represent real future-weather prediction.
- Evaluate the model with additional data and look more closely at missed rainy days.

## 💡 What I learned

This project helped me put the full machine learning workflow into practice. I learned that **data quality, careful preprocessing, and appropriate evaluation metrics matter just as much as model complexity**. I also gained experience building a neural network in PyTorch and interpreting its limitations.

---

*Academic Machine Learning project — Rainfall Prediction.*
