
set.seed(123)
library(tidyverse)
library(broom)

# 1) Load data
df <- read.table("airfoil_self_noise.dat", header = FALSE)
names(df) <- c("Frequency", "Angle_of_attack", "Chord_length",
               "Free_stream_velocity", "Suction_displacement_thickness",
               "Scaled_sound_pressure_level")

# Quick overview
glimpse(df)
summary(df)
cat("Missing values:\n"); print(colSums(is.na(df)))

# 2) EDA
ggplot(df, aes(Scaled_sound_pressure_level)) +
  geom_histogram(bins = 30, fill = "skyblue", color = "black") +
  labs(title = "SPL Distribution")

ggplot(df, aes(Free_stream_velocity, Scaled_sound_pressure_level)) +
  geom_point(alpha = 0.5) + geom_smooth(method = "loess", se = FALSE) +
  labs(title = "SPL vs Free-stream Velocity")

#Correlation Analysis 
cor_mat <- df %>%
  select_if(is.numeric) %>%  # select numeric columns only
  cor()                      # compute correlation matrix

# Round and print for readability
cat("Correlation Matrix (rounded to 2 decimals):\n")
print(round(cor_mat, 2))


library(ggplot2)
library(reshape2)  # for melting correlation matrix

cor_long <- melt(cor_mat)
ggplot(cor_long, aes(Var1, Var2, fill=value)) +
  geom_tile(color="white") +
  scale_fill_gradient2(low="blue", high="red", mid="white", 
                       midpoint=0, limit=c(-1,1), space="Lab", 
                       name="Correlation") +
  theme_minimal() +
  theme(axis.text.x = element_text(angle=45, vjust=1, hjust=1)) +
  labs(title="Correlation Heatmap of Numeric Features", x="", y="")


# 3) Feature engineering
df <- df %>%
  mutate(Freq_sq = Frequency^2,
         Vel_sq  = Free_stream_velocity^2,
         AoA_Vel = Angle_of_attack * Free_stream_velocity,
         log_Freq = log1p(Frequency))

# 4) Train/test split (80/20)
n <- nrow(df)
train_ids <- sample(n, size = 0.8 * n)
train <- df[train_ids, ]
test  <- df[-train_ids, ]
cat("Train:", nrow(train), " Test:", nrow(test), "\n")

# 5) 5-fold CV for linear regression
k <- 5
folds <- sample(rep(1:k, length.out = nrow(train)))
cv_results <- tibble(fold=integer(), rmse=double(), mae=double(), r2=double())

for(i in 1:k){
  tr <- train[folds != i, ]; val <- train[folds == i, ]
  model <- lm(Scaled_sound_pressure_level ~ ., data=tr)
  pred <- predict(model, val)
  
  rmse <- sqrt(mean((pred - val$Scaled_sound_pressure_level)^2))
  mae  <- mean(abs(pred - val$Scaled_sound_pressure_level))
  r2   <- 1 - sum((val$Scaled_sound_pressure_level - pred)^2) /
    sum((val$Scaled_sound_pressure_level - mean(val$Scaled_sound_pressure_level))^2)
  
  cv_results <- add_row(cv_results, fold=i, rmse=rmse, mae=mae, r2=r2)
}
print(cv_results)
cat("Mean CV RMSE:", round(mean(cv_results$rmse),2), 
    "MAE:", round(mean(cv_results$mae),2), 
    "R2:", round(mean(cv_results$r2),2), "\n")

# 6) Final model on full training set
final_lm <- lm(Scaled_sound_pressure_level ~ ., data=train)
summary(final_lm)

# 7) Evaluate on test set
test_preds <- predict(final_lm, test)
test_actuals <- test$Scaled_sound_pressure_level
test_rmse <- sqrt(mean((test_preds - test_actuals)^2))
test_mae  <- mean(abs(test_preds - test_actuals))
test_r2   <- 1 - sum((test_actuals - test_preds)^2) / sum((test_actuals - mean(test_actuals))^2)
cat("Test RMSE:", round(test_rmse,2), "MAE:", round(test_mae,2), "R2:", round(test_r2,2), "\n")

# 8) Diagnostic plots
test_df <- tibble(actual=test_actuals, predicted=test_preds, residual=test_actuals - test_preds)

ggplot(test_df, aes(actual, predicted)) +
  geom_point(alpha=0.6) + geom_abline(slope=1, intercept=0, color="red") +
  labs(title="Predicted vs Actual")

ggplot(test_df, aes(predicted, residual)) +
  geom_point(alpha=0.6) + geom_hline(yintercept=0, color="red") +
  labs(title="Residuals vs Predicted")

ggplot(test_df, aes(residual)) +
  geom_histogram(bins=30, fill="lightgreen", color="black") +
  labs(title="Residuals Distribution")

# 9) Feature importance (coefficients)
coefs <- tidy(final_lm) %>% arrange(desc(abs(estimate)))
print(coefs)

# 10) Save outputs
write_csv(df, "airfoil_features.csv")
write_csv(train, "airfoil_train.csv")
write_csv(test, "airfoil_test.csv")
write_csv(test_df, "airfoil_test_predictions.csv")
saveRDS(final_lm, "final_lm.rds")

# 11) Challenges, limitations, conclusions
# Challenges: minor multicollinearity, small feature engineering decisions
# Limitations: linear model may miss nonlinear patterns; future work: RF/GBM
# Conclusion: Model predicts SPL reasonably well; key features identified include Frequency, Free-stream velocity, and their engineered terms

# 12) Short summary for slides
cat("\n--- Slide Summary ---\n")
cat("Problem: Predict airfoil SPL from aerodynamic features.\n")
cat("Approach: Linear regression with basic feature engineering, 5-fold CV, evaluated on 20% holdout.\n")
cat("Test performance: RMSE =", round(test_rmse,2),
    " MAE =", round(test_mae,2),
    " R2 =", round(test_r2,2), "\n")
cat("Notes: Challenges, limitations, and key findings included.\n")
