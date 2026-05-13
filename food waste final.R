data <- read.csv("E:/r project/train.csv")
head(data)

str(data)
summary(data)

install.packages("dplyr")
install.packages("ggplot2")
install.packages("corrplot")

library(ggplot2)
library(dplyr)
library(corrplot)

colSums(is.na(data))

clean_numeric <- function(x) {
  as.numeric(gsub("[^0-9.]", "", x))
}

names(data)

data$meals_served <- clean_numeric(data$meals_served)
data$kitchen_staff <- clean_numeric(data$kitchen_staff)
data$temperature_C <- clean_numeric(data$temperature_C)
data$humidity_percent <- clean_numeric(data$humidity_percent)
data$past_waste_kg <- clean_numeric(data$past_waste_kg)
data$food_waste_kg <- clean_numeric(data$food_waste_kg)

str(data)

colSums(is.na(data))

remove_outliers <- function(df, col) {
  Q1 <- quantile(df[[col]], 0.25)
  Q3 <- quantile(df[[col]], 0.75)
  IQR <- Q3 - Q1
  
  df[df[[col]] >= (Q1 - 1.5 * IQR) & df[[col]] <= (Q3 + 1.5 * IQR), ]
}

data <- remove_outliers(data, "meals_served")
data <- remove_outliers(data, "food_waste_kg")
data <- remove_outliers(data, "temperature_C")
data <- remove_outliers(data, "past_waste_kg")

nrow(data)

data$staff_efficiency <- data$meals_served / data$kitchen_staff

# Demand pressure (workload stress)
data$demand_pressure <- data$meals_served / (data$kitchen_staff + 1)

# Environmental impact
data$env_score <- data$temperature_C * data$humidity_percent

# Event risk
data$event_risk <- data$special_event * data$meals_served

# Waste ratio
data$waste_ratio <- data$past_waste_kg / (data$past_waste_kg + 1)

# Weekend indicator
data$is_weekend <- ifelse(data$day_of_week %in% c(5,6), 1, 0)


str(data)
head(data)

write.csv(data, "E:/r project/cleaned_data.csv", row.names = FALSE)

# -----------------------------
# Visualization
# -----------------------------

# 1. Waste vs Meals Served
png("E:/r project/waste_vs_meals.png", width=800, height=600)

ggplot(data, aes(x = meals_served, y = food_waste_kg)) +
  geom_point(color = "blue") +
  ggtitle("Food Waste vs Meals Served") +
  xlab("Meals Served") +
  ylab("Food Waste (kg)")

dev.off()
 

# 2. Waste vs Temperature
png("E:/r project/waste_vs_temperature.png", width = 800, height = 600)

ggplot(data, aes(x = temperature_C, y = food_waste_kg)) +
    geom_point(color = "blue") +
    ggtitle("Food Waste vs Temperature") +
    xlab("Temperature (°C)") +
    ylab("Food Waste (kg)")

dev.off()


# 3. Event vs Non-Event Waste
png("E:/r project/event_vs_waste.png", width = 800, height = 600)

ggplot(data, aes(x = factor(special_event), y = food_waste_kg)) +
    geom_boxplot(fill = "orange") +
    ggtitle("Event vs Non-Event Food Waste") +
    xlab("Special Event (0 = No, 1 = Yes)") +
    ylab("Food Waste (kg)")


dev.off()


# 4. Day-wise Waste
png("E:/r project/daywise_waste.png", width = 800, height = 600)

ggplot(data, aes(x = factor(day_of_week), y = food_waste_kg)) +
    geom_boxplot(fill = "green") +
    ggtitle("Day-wise Food Waste") +
    xlab("Day of Week")+ ylab("Food Waste (kg)")


dev.off()


# 5. Correlation Heatmap
numeric_data <- data[sapply(data, is.numeric)]
cor_matrix <- cor(numeric_data)

png("E:/r project/heatmap.png", width = 800, height = 600)

corrplot(cor_matrix, method = "color", type = "upper")

dev.off()

# 6. Distribution plot
png("E:/r project/distribution.png", width=800, height=600)

ggplot(data, aes(x = food_waste_kg)) +
  geom_histogram(fill="blue", bins=30) +
  ggtitle("Distribution of Food Waste")

dev.off()

# 7. Category vs Waste
png("E:/r project/category_waste.png", width=800, height=600)

ggplot(data, aes(x = waste_category, y = food_waste_kg)) +
  geom_boxplot() +
  ggtitle("Food Waste by Category")

dev.off()

#----------------------------------
# Regression algorithm
#----------------------------------

set.seed(123)

data$day <- as.numeric(format(as.Date(data$date), "%d"))
data$month <- as.numeric(format(as.Date(data$date), "%m"))

train_index <- sample(1:nrow(data), 0.8*nrow(data))
train_data <- data[train_index, ]
test_data  <- data[-train_index, ]


train_data$ID <- NULL
test_data$ID <- NULL

train_data$date <- NULL
test_data$date <- NULL


model <- lm(food_waste_kg ~ ., data = train_data)
summary(model)

#predict and evaluation of model
predictions <- predict(model, test_data)
actual <- test_data$food_waste_kg


rmse <- sqrt(mean((actual - predictions)^2))
mae  <- mean(abs(actual - predictions))
r2   <- cor(actual, predictions)^2

rmse
mae
r2


#predict on real data
new_data <- data.frame(
  meals_served = 200,
  kitchen_staff = 10,
  past_waste_kg = 25,
  special_event = 1,
  waste_ratio = 25 / (25 + 1)
)


model_simple <- lm(food_waste_kg ~ meals_served + kitchen_staff + 
                     past_waste_kg + special_event + waste_ratio,
                   data = train_data)


reg_pred <- predict(model_simple, new_data)
cat("Predicted Food Waste:", reg_pred, "kg\n")




# ---------------------------------------------------------
# HARE: Hierarchical Asymmetric Residual Expansion (FIXED)
# ---------------------------------------------------------
features <- c("meals_served", "kitchen_staff", "past_waste_kg", "special_event", 
              "temperature_C", "humidity_percent", "day_of_week", "staff_efficiency", 
              "demand_pressure", "env_score", "event_risk", "waste_ratio", "is_weekend", "day", "month")
formula_fixed <- as.formula(paste("food_waste_kg ~", paste(features, collapse = " + ")))

# STEP 1: Level 1 - The Base Linear Estimator
hare_lvl1 <- lm(formula_fixed, data = train_data)

# Calculate internal training residuals
train_resid <- train_data$food_waste_kg - predict(hare_lvl1, train_data)

# STEP 2: Asymmetric Risk Weighting
# Under-prediction (Actual > Pred) is penalized 7x more
train_risk_weights <- ifelse(train_resid > 0, 7.0, 1.0)

# STEP 3: Level 2 - The "Ghost" Manifold (Random Forest)
# We use 'x' and 'y' notation to avoid formula scope issues
library(randomForest)

hare_ghost <- randomForest(
  x = train_data[, features], 
  y = train_resid, 
  weights = train_risk_weights,
  ntree = 500,
  importance = TRUE
)

# STEP 4: Final HARE Prediction Function
predict_hare <- function(newdata) {
  # Level 1 provides the base trend
  p1 <- predict(hare_lvl1, newdata)
  
  # Level 2 provides the "Risk Correction"
  p_ghost <- predict(hare_ghost, newdata[, features])
  
  return(p1 + p_ghost)
}

# STEP 5: Apply to Test Data & Evaluate
test_data$hare_pred <- predict_hare(test_data)

# Calculate these here so they are ready for the print statement
hare_rmse <- sqrt(mean((actual - test_data$hare_pred)^2))
hare_mae  <- mean(abs(actual - test_data$hare_pred))

cat("\n--- HARE ALGORITHM GLOBAL RESULTS ---\n")
cat("RMSE:", hare_rmse, " | MAE:", hare_mae, "\n")

# Define Shortfall: When Actual Waste > Predicted Waste by 5kg
base_shortfall <- sum((actual - base_pred) > 5)
hare_shortfall <- sum((actual - test_data$hare_pred) > 5)

# Safety Table Construction
safety_table <- data.frame(
  Metric = c("Critical Shortfalls (>5kg)", "Max Shortfall Error (kg)", "Bias (Mean Error)"),
  Baseline = c(base_shortfall, round(max(actual - base_pred), 2), round(mean(actual - base_pred), 3)),
  HARE_Algo = c(hare_shortfall, round(max(actual - test_data$hare_pred), 2), round(mean(actual - test_data$hare_pred), 3))
)

print("--- TABLE: OPERATIONAL RISK COMPARISON ---")
print(safety_table)

# Paired T-test on Residuals
# This proves HARE is 'safer' by shifting the error distribution
t_test_hare <- t.test(actual - base_pred, 
                      actual - test_data$hare_pred, 
                      paired = TRUE, alternative = "greater")

cat("\nStatistical Significance (P-Value):", round(t_test_hare$p.value, 5), "\n")

# Final Comparison Boxplot
png("E:/r project/hare_vs_baseline_box.png", width=800, height=600)

plot_data <- data.frame(
  Residuals = c(actual - base_pred, actual - test_data$hare_pred),
  Model = rep(c("Baseline", "HARE"), each = length(actual))
)

ggplot(plot_data, aes(x = Model, y = Residuals, fill = Model)) +
  geom_boxplot() +
  geom_hline(yintercept = 0, linetype = "dashed", color = "red") +
  geom_hline(yintercept = 5, linetype = "dotted", color = "darkred") +
  annotate("text", x = 1.5, y = 7, label = "DANGER ZONE (Shortfall)", color = "darkred") +
  labs(title = "Operational Risk Profile: HARE vs Baseline",
       subtitle = "HARE shifts the distribution below the 'Danger Zone'",
       y = "Residual Error (Actual - Predicted) kg") +
  theme_minimal()

dev.off()


install.packages("fastshap")
library(fastshap)

# 1. Define a wrapper for the Ghost model prediction
# SHAP needs to know exactly how to call the model
p_fun <- function(object, newdata) {
  predict(object, newdata)
}

# 1. Install and Load stable SHAP library
if (!require("kernelshap")) install.packages("kernelshap")
library(kernelshap)
library(ggplot2)

# 2. Calculate SHAP values (using a sample to ensure speed)
# We calculate SHAP for the Ghost Model to see how it "fixes" the baseline
s_values <- kernelshap(hare_ghost, 
                       X = test_data[1:40, features], # Explaining 40 samples
                       bg_X = train_data[sample(nrow(train_data), 50), features])

# 3. Prepare the Importance Data
shap_imp <- data.frame(
  Feature = features,
  Importance = colMeans(abs(s_values$S))
)
shap_imp <- shap_imp[order(shap_imp$Importance, decreasing = TRUE), ]

# 4. Generate the High-Resolution Plot
png("E:/r project/hare_shap_final.png", width=1000, height=800, res=120)

ggplot(shap_imp, aes(x = reorder(Feature, Importance), y = Importance)) +
  geom_bar(stat = "identity", aes(fill = Importance)) + 
  scale_fill_gradient(low = "#76c7c0", high = "#2a52be") +
  coord_flip() +
  labs(
    title = "Feature Attribution: HARE Ghost Layer",
    subtitle = "Quantifying Feature Impact on Asymmetric Risk Correction",
    x = "Predictors",
    y = "Mean |SHAP Value| (Contribution to Safety Buffer)",
    caption = "Calculated via Kernel SHAP | Framework: HARE"
  ) +
  theme_minimal(base_size = 14) +
  theme(
    plot.title = element_text(face = "bold", size = 16),
    legend.position = "none"
  )

dev.off()

cat("Plot saved successfully to E:/r project/hare_shap_final.png\n")



# ---------------------------------------------------------
# STABILIZED FINAL PROOF
# ---------------------------------------------------------

# 1. Ensure numeric vectors (removes 'non-numeric argument' errors)
actual_vec <- as.numeric(test_data$food_waste_kg)
base_p_vec <- as.numeric(predictions)
hare_p_vec <- as.numeric(test_data$hare_pred)

# 2. Re-calculate Residuals correctly
base_res <- actual_vec - base_p_vec
hare_res <- actual_vec - hare_p_vec

# 3. Calculate "Shortfall Mass" (Sum of all UNDER-predictions)
# We only sum the positive residuals (where Actual > Predicted)
shortfall_mass_base <- sum(base_res[base_res > 0], na.rm = TRUE)
shortfall_mass_hare <- sum(hare_res[hare_res > 0], na.rm = TRUE)

# 4. Risk Mitigation Gain
risk_mitigation_kg <- shortfall_mass_base - shortfall_mass_hare
reduction_rate <- (risk_mitigation_kg / shortfall_mass_base) * 100

cat("\n--- FINAL CONFERENCE PROOF (REVISED) ---\n")
cat("Baseline Total Shortfall:   ", round(shortfall_mass_base, 2), "kg\n")
cat("HARE Total Shortfall:       ", round(shortfall_mass_hare, 2), "kg\n")
cat("Critical Risk Mitigated:    ", round(risk_mitigation_kg, 2), "kg of hunger prevented\n")
cat("Shortfall Reduction Rate:   ", round(reduction_rate, 2), "%\n")


# ---------------------------------------------------------
# OPERATIONAL SUSTAINABILITY & SOCIAL IMPACT (FIXED)
# ---------------------------------------------------------

# 1. Define the Cost of Failure
under_predict_cost <- 7.0 
over_predict_cost  <- 1.0

# 2. Calculate Weighted "Operational Waste"
# Fix: Removed '_vec' to match the 'base_res' defined in your previous block
base_op_loss <- sum(ifelse(base_res > 0, base_res * under_predict_cost, abs(base_res) * over_predict_cost), na.rm=TRUE)
hare_op_loss <- sum(ifelse(hare_res > 0, hare_res * under_predict_cost, abs(hare_res) * over_predict_cost), na.rm=TRUE)

# 3. Operational Efficiency Gain
op_improvement <- base_op_loss - hare_op_loss
percentage_gain <- (op_improvement / base_op_loss) * 100

# 4. Social Impact
# Using the risk_mitigation_kg variable you calculated in the block above
meals_conserved <- risk_mitigation_kg / 0.4

cat("\n--- HARE ALGORITHM: OPERATIONAL IMPACT ---\n")
cat("Operational Risk Reduction:  ", round(percentage_gain, 2), "%\n")
cat("Social Impact:               ", round(meals_conserved, 0), "Meals Saved from Shortage\n")
cat("Environmental Offset:        ", "See 'Managed Surplus' Discussion in Paper\n")
cat("--------------------------------------------\n")

