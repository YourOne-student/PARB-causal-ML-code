# ============================================================
# Example script for visualizing model predictions and
# DoubleML effect estimates
#
# This script uses anonymized example files and does not include
# the original dataset.
#
# Required input files:
# 1. data_example/prediction_results_example.csv
#    Columns: actual, predicted, dataset
#
# 2. results_example/doubleml_results_example.csv
#    Columns: variable, estimate, ci_lower, ci_upper, p_value
# ============================================================

library(ggplot2)

# ------------------------------------------------------------
# 1. Create output directory
# ------------------------------------------------------------

if (!dir.exists("figures")) {
  dir.create("figures")
}

# ------------------------------------------------------------
# 2. Plot observed vs predicted PARB density
# ------------------------------------------------------------

prediction_file <- "data_example/prediction_results_example.csv"

prediction_data <- read.csv(prediction_file)

# If the prediction column is named "predict", rename it to "predicted"
if ("predict" %in% names(prediction_data) && !"predicted" %in% names(prediction_data)) {
  names(prediction_data)[names(prediction_data) == "predict"] <- "predicted"
}

required_prediction_cols <- c("actual", "predicted", "dataset")

missing_prediction_cols <- setdiff(required_prediction_cols, names(prediction_data))

if (length(missing_prediction_cols) > 0) {
  stop(
    paste(
      "The prediction file is missing the following columns:",
      paste(missing_prediction_cols, collapse = ", ")
    )
  )
}

# Calculate MSE and R2 for each dataset
calculate_metrics <- function(df) {
  mse <- mean((df$actual - df$predicted)^2, na.rm = TRUE)
  r2 <- 1 - sum((df$actual - df$predicted)^2, na.rm = TRUE) /
    sum((df$actual - mean(df$actual, na.rm = TRUE))^2, na.rm = TRUE)
  
  return(c(MSE = mse, R2 = r2))
}

train_metrics <- calculate_metrics(subset(prediction_data, dataset == "Train"))
test_metrics  <- calculate_metrics(subset(prediction_data, dataset == "Test"))

train_label <- paste0(
  "Training: MSE = ", round(train_metrics["MSE"], 3),
  ", R² = ", round(train_metrics["R2"], 3)
)

test_label <- paste0(
  "Testing: MSE = ", round(test_metrics["MSE"], 3),
  ", R² = ", round(test_metrics["R2"], 3)
)

axis_min <- min(c(prediction_data$actual, prediction_data$predicted), na.rm = TRUE)
axis_max <- max(c(prediction_data$actual, prediction_data$predicted), na.rm = TRUE)

label_x <- axis_min + 0.05 * (axis_max - axis_min)
label_y1 <- axis_max - 0.08 * (axis_max - axis_min)
label_y2 <- axis_max - 0.16 * (axis_max - axis_min)

prediction_plot <- ggplot(
  prediction_data,
  aes(x = actual, y = predicted, fill = dataset, shape = dataset)
) +
  geom_point(color = "black", size = 3.0, stroke = 0.35) +
  geom_smooth(
    data = subset(prediction_data, dataset == "Train"),
    method = "lm",
    se = TRUE,
    alpha = 0.30
  ) +
  geom_smooth(
    data = subset(prediction_data, dataset == "Test"),
    method = "lm",
    se = TRUE,
    alpha = 0.15
  ) +
  geom_abline(
    intercept = 0,
    slope = 1,
    linewidth = 0.6,
    linetype = "dashed"
  ) +
  annotate(
    "text",
    x = label_x,
    y = label_y1,
    label = train_label,
    hjust = 0,
    size = 4
  ) +
  annotate(
    "text",
    x = label_x,
    y = label_y2,
    label = test_label,
    hjust = 0,
    size = 4
  ) +
  coord_equal(xlim = c(axis_min, axis_max), ylim = c(axis_min, axis_max)) +
  labs(
    x = "Observed log-transformed PARB density",
    y = "Predicted log-transformed PARB density",
    subtitle = "PARB density predicted by selected physicochemical indicators"
  ) +
  theme_bw(base_size = 14) +
  theme(
    panel.grid = element_blank(),
    legend.position = "none",
    axis.text = element_text(size = 12),
    axis.title = element_text(size = 14)
  )

print(prediction_plot)

ggsave(
  filename = "figures/predicted_vs_observed_example.png",
  plot = prediction_plot,
  width = 4.5,
  height = 4.5,
  dpi = 600
)

# ------------------------------------------------------------
# 3. Plot DoubleML effect estimates with 95% confidence intervals
# ------------------------------------------------------------

effect_file <- "results_example/doubleml_results_example.csv"

effect_results <- read.csv(effect_file)

required_effect_cols <- c("variable", "estimate", "ci_lower", "ci_upper", "p_value")

missing_effect_cols <- setdiff(required_effect_cols, names(effect_results))

if (length(missing_effect_cols) > 0) {
  stop(
    paste(
      "The effect result file is missing the following columns:",
      paste(missing_effect_cols, collapse = ", ")
    )
  )
}

# Select the top 15 variables by absolute estimated effect
top_effects <- effect_results[order(abs(effect_results$estimate), decreasing = TRUE), ][1:15, ]

# Reorder variables for plotting
top_effects <- top_effects[order(top_effects$estimate), ]
top_effects$variable <- factor(top_effects$variable, levels = top_effects$variable)

# Mark statistical significance
top_effects$significance <- ifelse(top_effects$p_value < 0.05, "Significant", "Not significant")

effect_plot <- ggplot(top_effects, aes(x = estimate, y = variable)) +
  geom_point(aes(color = significance), size = 3) +
  geom_errorbarh(
    aes(xmin = ci_lower, xmax = ci_upper),
    height = 0.25,
    linewidth = 0.7
  ) +
  geom_vline(
    xintercept = 0,
    linetype = "dashed",
    linewidth = 0.7
  ) +
  labs(
    title = "Top 15 DoubleML Effect Estimates",
    x = "Estimated effect",
    y = NULL,
    color = "Statistical significance"
  ) +
  theme_classic(base_size = 13) +
  theme(
    axis.text.y = element_text(size = 11),
    plot.title = element_text(size = 15, face = "bold"),
    legend.position = "right"
  )

print(effect_plot)

ggsave(
  filename = "figures/doubleml_effect_estimates_example.png",
  plot = effect_plot,
  width = 6.5,
  height = 5,
  dpi = 600
)

# ============================================================
# Example script for H2O AutoML algorithm screening
#
# This script demonstrates how to use H2O AutoML to screen
# candidate machine learning algorithms for PARB prediction.
#
# The original dataset is not included due to data restrictions.
# Users should replace the example file with their own processed
# data matrix.
#
# Required input file:
# data_example/model_input_example.csv
#
# Required columns:
# - One response variable, e.g., "target"
# - Multiple predictor variables
# ============================================================

library(h2o)

# ------------------------------------------------------------
# 1. Initialize H2O
# ------------------------------------------------------------

h2o.init()

# ------------------------------------------------------------
# 2. Load example dataset
# ------------------------------------------------------------

data_file <- "data_example/model_input_example.csv"

data_df <- read.csv(data_file, check.names = TRUE)

# ------------------------------------------------------------
# 3. Define response and predictor variables
# ------------------------------------------------------------

# Replace "target" with the name of your response variable.
# For example, this could be log-transformed PARB cell density.
y <- "target"

# Use all other columns as predictors.
# If your dataset contains sample IDs or grouping variables,
# remove them from x.
x <- setdiff(names(data_df), y)

# Optional: remove non-feature columns if present
non_feature_cols <- c("SampleID", "Site", "Date")
x <- setdiff(x, non_feature_cols)

# Check whether the response variable exists
if (!y %in% names(data_df)) {
  stop("The response variable was not found in the input dataset.")
}

# ------------------------------------------------------------
# 4. Convert data to H2O frame
# ------------------------------------------------------------

data_h2o <- as.h2o(data_df)

# ------------------------------------------------------------
# 5. Split data into training and test sets
# ------------------------------------------------------------

seed_now <- 2026

splits <- h2o.splitFrame(
  data = data_h2o,
  ratios = 0.85,
  seed = seed_now
)

train <- splits[[1]]
test  <- splits[[2]]

# ------------------------------------------------------------
# 6. Run H2O AutoML for algorithm screening
# ------------------------------------------------------------

aml <- h2o.automl(
  x = x,
  y = y,
  training_frame = train,
  max_models = 10,
  exclude_algos = c("XGBoost"),
  seed = seed_now,
  sort_metric = "MSE"
)

# Record the random seed used in this run
seed_now

# ------------------------------------------------------------
# 7. Export AutoML leaderboard
# ------------------------------------------------------------

leaderboard <- aml@leaderboard
leaderboard_df <- as.data.frame(leaderboard)

if (!dir.exists("results_example")) {
  dir.create("results_example")
}

write.csv(
  leaderboard_df,
  file = "results_example/automl_leaderboard_example.csv",
  row.names = FALSE
)

# ------------------------------------------------------------
# 8. Extract the best model
# ------------------------------------------------------------

best_model <- h2o.getModel(aml@leader@model_id)

best_model_id <- aml@leader@model_id

cat("Best model ID:\n")
print(best_model_id)

cat("\nAutoML leaderboard:\n")
print(leaderboard_df)

# ------------------------------------------------------------
# 9. Evaluate best model on training and test sets
# ------------------------------------------------------------

train_perf <- h2o.performance(best_model, newdata = train)
test_perf  <- h2o.performance(best_model, newdata = test)

train_mse <- h2o.mse(train_perf)
test_mse  <- h2o.mse(test_perf)

train_r2 <- h2o.r2(train_perf)
test_r2  <- h2o.r2(test_perf)

performance_summary <- data.frame(
  seed = seed_now,
  best_model_id = best_model_id,
  train_MSE = train_mse,
  test_MSE = test_mse,
  train_R2 = train_r2,
  test_R2 = test_r2
)

write.csv(
  performance_summary,
  file = "results_example/automl_best_model_performance_example.csv",
  row.names = FALSE
)

print(performance_summary)

# ------------------------------------------------------------
# 10. Save variable importance if available
# ------------------------------------------------------------

varimp_df <- tryCatch(
  {
    as.data.frame(h2o.varimp(best_model))
  },
  error = function(e) {
    message("Variable importance is not available for this model type.")
    return(NULL)
  }
)

if (!is.null(varimp_df)) {
  write.csv(
    varimp_df,
    file = "results_example/best_model_variable_importance_example.csv",
    row.names = FALSE
  )
}

# ------------------------------------------------------------
# 11. Predict on training and test sets
# ------------------------------------------------------------

train_pred <- as.data.frame(h2o.predict(best_model, train))
test_pred  <- as.data.frame(h2o.predict(best_model, test))

train_actual <- as.data.frame(train[, y])
test_actual  <- as.data.frame(test[, y])

prediction_results <- rbind(
  data.frame(
    actual = train_actual[[1]],
    predicted = train_pred$predict,
    dataset = "Train"
  ),
  data.frame(
    actual = test_actual[[1]],
    predicted = test_pred$predict,
    dataset = "Test"
  )
)

write.csv(
  prediction_results,
  file = "results_example/prediction_results_example.csv",
  row.names = FALSE
)

# ------------------------------------------------------------
# 12. Shut down H2O
# ------------------------------------------------------------

# Uncomment the following line if you want to close the H2O cluster
# h2o.shutdown(prompt = FALSE)

# ============================================================
# Example script for DoubleML-based potential effect estimation
#
# This script demonstrates the causal machine learning workflow
# used to estimate potential effects of environmental variables
# on the target response.
#
# The original dataset is not included due to data restrictions.
# Users should replace the example file with their own processed
# data matrix.
#
# Required input file:
# data_example/doubleml_input_example.csv
#
# Required columns:
# - target: response variable
# - treatment variables: treatment_1, treatment_2, ...
# - covariates: covariate_1, covariate_2, ...
# ============================================================

library(DoubleML)
library(mlr3)
library(mlr3learners)
library(data.table)
library(dplyr)
library(ggplot2)

# ------------------------------------------------------------
# 1. Load example dataset
# ------------------------------------------------------------

data_file <- "data_example/doubleml_input_example.csv"

data_df <- read.csv(data_file, check.names = TRUE)

# ------------------------------------------------------------
# 2. Define outcome, treatment variables, and covariates
# ------------------------------------------------------------

# Response variable.
# In the real analysis, this can be log-transformed PARB density.
outcome_var <- "target"

# Candidate treatment variables.
# Replace these names with environmental variables in your own dataset.
treatment_vars <- c(
  "treatment_1",
  "treatment_2",
  "treatment_3",
  "treatment_4",
  "treatment_5"
)

# Covariates used for adjustment.
# These should be selected according to the study design and DAG.
covariates <- c(
  "covariate_1",
  "covariate_2",
  "covariate_3"
)

# Check required columns
required_cols <- c(outcome_var, treatment_vars, covariates)

missing_cols <- setdiff(required_cols, names(data_df))

if (length(missing_cols) > 0) {
  stop(
    paste(
      "The following required columns are missing:",
      paste(missing_cols, collapse = ", ")
    )
  )
}

# ------------------------------------------------------------
# 3. Create output folder
# ------------------------------------------------------------

if (!dir.exists("results_example")) {
  dir.create("results_example")
}

if (!dir.exists("figures")) {
  dir.create("figures")
}

# ------------------------------------------------------------
# 4. Define random seeds
# ------------------------------------------------------------

seed_list <- c(
  202601, 202602, 202603, 202604, 202605,
  202606, 202607, 202608, 202609, 202610
)

# Object for storing all results
all_results <- list()

# ------------------------------------------------------------
# 5. Repeated DoubleML analysis
# ------------------------------------------------------------

for (seed_now in seed_list) {
  
  set.seed(seed_now)
  
  cat("\n============================================================\n")
  cat("Running DoubleML with seed:", seed_now, "\n")
  cat("============================================================\n")
  
  for (treatment_now in treatment_vars) {
    
    cat("Treatment variable:", treatment_now, "\n")
    
    # Define variables used in the current DoubleML model
    x_cols_now <- covariates
    
    # Create DoubleML data object
    dml_data <- DoubleMLData$new(
      data = data.table(data_df),
      y_col = outcome_var,
      d_cols = treatment_now,
      x_cols = x_cols_now
    )
    
    # Define machine learning learners
    # Random forest regression is used for both the outcome model
    # and the treatment model.
    learner_l <- lrn(
      "regr.ranger",
      num.trees = 500
    )
    
    learner_m <- lrn(
      "regr.ranger",
      num.trees = 500
    )
    
    # Construct DoubleML partially linear regression model
    dml_plr <- DoubleMLPLR$new(
      data = dml_data,
      ml_l = learner_l,
      ml_m = learner_m,
      n_folds = 5,
      score = "partialling out"
    )
    
    # Fit model
    dml_plr$fit()
    
    # Bootstrap confidence intervals
    dml_plr$bootstrap(
      method = "normal",
      n_rep_boot = 1000
    )
    
    # Extract confidence interval
    ci_df <- as.data.frame(dml_plr$confint(level = 0.95))
    
    # Store results
    result_now <- data.frame(
      seed = seed_now,
      treatment = treatment_now,
      estimate = as.numeric(dml_plr$coef),
      std_error = as.numeric(dml_plr$se),
      t_value = as.numeric(dml_plr$t_stat),
      p_value = as.numeric(dml_plr$pval),
      ci_lower = ci_df[1, 1],
      ci_upper = ci_df[1, 2]
    )
    
    all_results[[paste(seed_now, treatment_now, sep = "_")]] <- result_now
  }
}

# ------------------------------------------------------------
# 6. Combine repeated results
# ------------------------------------------------------------

results_all <- bind_rows(all_results)

write.csv(
  results_all,
  file = "results_example/doubleml_all_seed_results_example.csv",
  row.names = FALSE
)

# ------------------------------------------------------------
# 7. Summarize results across random seeds
# ------------------------------------------------------------

results_summary <- results_all %>%
  group_by(treatment) %>%
  summarise(
    estimate = mean(estimate, na.rm = TRUE),
    std_error = mean(std_error, na.rm = TRUE),
    ci_lower = mean(ci_lower, na.rm = TRUE),
    ci_upper = mean(ci_upper, na.rm = TRUE),
    p_value = mean(p_value, na.rm = TRUE),
    estimate_sd = sd(estimate, na.rm = TRUE),
    significant_frequency = sum(p_value < 0.05, na.rm = TRUE),
    n_runs = n(),
    .groups = "drop"
  ) %>%
  arrange(desc(abs(estimate)))

# BH-FDR correction
results_summary$p_adj_BH <- p.adjust(
  results_summary$p_value,
  method = "BH"
)

write.csv(
  results_summary,
  file = "results_example/doubleml_summary_results_example.csv",
  row.names = FALSE
)

# ------------------------------------------------------------
# 8. Plot top effect estimates
# ------------------------------------------------------------

top_n <- min(15, nrow(results_summary))

plot_data <- results_summary %>%
  slice_head(n = top_n) %>%
  arrange(estimate)

plot_data$treatment <- factor(
  plot_data$treatment,
  levels = plot_data$treatment
)

plot_data$significance <- ifelse(
  plot_data$p_adj_BH < 0.05,
  "BH-FDR significant",
  "Not significant"
)

effect_plot <- ggplot(
  plot_data,
  aes(x = estimate, y = treatment)
) +
  geom_point(aes(color = significance), size = 3) +
  geom_errorbarh(
    aes(xmin = ci_lower, xmax = ci_upper),
    height = 0.25,
    linewidth = 0.7
  ) +
  geom_vline(
    xintercept = 0,
    linetype = "dashed",
    linewidth = 0.7
  ) +
  labs(
    title = "DoubleML Effect Estimates",
    x = "Estimated effect",
    y = NULL,
    color = "Significance"
  ) +
  theme_classic(base_size = 13) +
  theme(
    axis.text.y = element_text(size = 11),
    plot.title = element_text(size = 15, face = "bold"),
    legend.position = "right"
  )

print(effect_plot)

ggsave(
  filename = "figures/doubleml_effect_estimates_example.png",
  plot = effect_plot,
  width = 6.5,
  height = 5,
  dpi = 600
)

# ------------------------------------------------------------
# 9. Print final summary
# ------------------------------------------------------------

cat("\nDoubleML summary results:\n")
print(results_summary)
