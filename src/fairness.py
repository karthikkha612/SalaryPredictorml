
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

def check_fairness(df, model, sensitive_features, target="Expected_CTC"):
    
    for sensitive_feature in sensitive_features:
        if sensitive_feature not in df.columns:
            print(f" Sensitive feature '{sensitive_feature}' not found in dataset. Skipping.")
            continue
        if target not in df.columns:
            print(f"  Target column '{target}' not found in dataset. Skipping.")
            continue

        X = df.drop(columns=[target] + sensitive_features, errors='ignore')
        y_true = df[target].values

        try:
            y_pred = model.predict(X)
        except Exception as e:
            print(f"  Could not run fairness check due to error: {e}")
            continue

        df_eval = df.copy()
        df_eval["Predicted"] = y_pred

       
        group_means = df_eval.groupby(sensitive_feature, group_keys=False)["Predicted"].mean()
        print(f"\n🔹 Fairness Check: Average Predicted Salary by {sensitive_feature}")
        for group, avg_salary in group_means.items():
            print(f"  {sensitive_feature} = {group}: Avg Predicted Salary = {avg_salary:.2f}")
        print(f"  Disparity between groups = {group_means.max() - group_means.min():.2f}")

        threshold = np.median(y_pred)
        group_high_rate = df_eval.groupby(sensitive_feature)["Predicted"].apply(lambda x: (x >= threshold).mean())
        min_rate = group_high_rate.min()
        max_rate = group_high_rate.max()
        disparate_impact = min_rate / max_rate if max_rate > 0 else np.nan

        print(f"\n🔹 Disparate Impact Ratio by {sensitive_feature} (min/max high salary rate)")
        print(group_high_rate)
        print(f"  Overall Disparate Impact Ratio: {disparate_impact:.3f}")

        high_salary_threshold = np.percentile(y_true, 75)
        df_eval["HighTrue"] = y_true >= high_salary_threshold
        df_eval["HighPred"] = y_pred >= threshold

        eo_rates = df_eval[df_eval["HighTrue"]].groupby(sensitive_feature)["HighPred"].mean()
        eo_disparity = eo_rates.max() - eo_rates.min()

        print(f"\n🔹 Equal Opportunity (High Salary True Positives) by {sensitive_feature}:")
        print(eo_rates)
        print(f"  Equal Opportunity Disparity: {eo_disparity:.3f}")

       
        tpr_rates = df_eval[df_eval["HighTrue"]].groupby(sensitive_feature)["HighPred"].mean()
        fpr_rates = df_eval[~df_eval["HighTrue"]].groupby(sensitive_feature)["HighPred"].mean()
        eo_odds_disparity = max(tpr_rates.max()-tpr_rates.min(), fpr_rates.max()-fpr_rates.min())

        print(f"\n🔹 Equalized Odds (TPR & FPR) by {sensitive_feature}:")
        print(" TPR (High Salary) by Group:\n", tpr_rates)
        print(" FPR (Low Salary) by Group:\n", fpr_rates)
        print(f"  Equalized Odds Disparity: {eo_odds_disparity:.3f}")

       
        plots_dir = "fairness_plots"
        os.makedirs(plots_dir, exist_ok=True)

       
        plt.figure(figsize=(10,6))
        group_means.sort_values().plot(kind="bar", color="skyblue")
        plt.title(f"Average Predicted Salary by {sensitive_feature}")
        plt.ylabel("Predicted Salary")
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(os.path.join(plots_dir, f"avg_predicted_salary_{sensitive_feature}.png"))
        plt.close()

       
        plt.figure(figsize=(10,6))
        group_high_rate.sort_values().plot(kind="bar", color="lightcoral")
        plt.axhline(y=disparate_impact, color='r', linestyle='--', label='Overall Disparate Impact Ratio')
        plt.title(f"Disparate Impact by {sensitive_feature}")
        plt.ylabel("High Salary Rate")
        plt.xticks(rotation=45)
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(plots_dir, f"disparate_impact_{sensitive_feature}.png"))
        plt.close()

      
        plt.figure(figsize=(10,6))
        tpr_rates.plot(kind="bar", color="darkgreen", alpha=0.7, label="TPR")
        fpr_rates.plot(kind="bar", color="darkred", alpha=0.7, label="FPR")
        plt.title(f"Equalized Odds (TPR & FPR) by {sensitive_feature}")
        plt.ylabel("Rate")
        plt.xticks(rotation=45)
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(plots_dir, f"equalized_odds_{sensitive_feature}.png"))
        plt.close()


def mitigate_bias(X_train, y_train, df, sensitive_feature="Department"):
    
    import pandas as pd

    if sensitive_feature not in df.columns:
        print(f" Sensitive feature '{sensitive_feature}' not found in dataset. Skipping bias mitigation.")
        return X_train, y_train

    print("Balancing training data across sensitive groups...")

   
    train_df = X_train.copy()
    train_df["Target"] = y_train.values
    train_df[sensitive_feature] = df.loc[X_train.index, sensitive_feature].values

    max_size = train_df[sensitive_feature].value_counts().max()

   
    balanced_groups = []
    for group_name, group_df in train_df.groupby(sensitive_feature):
        n_samples = max_size
        sampled_df = group_df.sample(n=n_samples, replace=True, random_state=42)
        balanced_groups.append(sampled_df)

    balanced_df = pd.concat(balanced_groups).reset_index(drop=True)

   
    X_balanced = balanced_df.drop(columns=["Target"])
    y_balanced = balanced_df["Target"]

    print(f" Bias mitigation complete. Data balanced to {max_size} samples per group.")

    return X_balanced, y_balanced
