#ML2 Assignment 
#Marina Nikon

#BACKGROUND:
#The data is a marketing campaign data of a skin care clinic associated with its success.


#Description of variable
#Success: Response to marketing campaign of Skin Care Clinic which offers both 
#products and services. (1: email Opened, 0: email not opened)
#AGE: Age Group of Customer
#Recency_Service: Number of days since last service purchase
#Recency_Product: Number of days since last product purchase
#Bill_Service: Total bill amount for service in last 3 months
#Bill_Product: Total bill amount for products in last 3 months
#Gender (1: Male, 2: Female)

#Note: Answer following questions using entire data and do not create test data.

#Load necessary libraries
library(dplyr)
install.packages("partykit") # to build model Decision Tree
library(partykit) # for visualization the tree
library(grid) # for visualization the tree
library(ROCR) # For ROC curve and AUC calculations
library(caret) # for Confusion Matrix
library(randomForest) # to build model Random Forest
install.packages("neuralnet") # to build model Neural Networks
library(neuralnet)


#QUESTIONS
#------------------------------
# - Import Email Campaign data.                                                       
#------------------------------

# Load the data
campaign<-read.csv("Email_Campaign.csv", header = TRUE) # Import data
head(campaign) # View first 6 rows
dim(campaign) # Check the dimension of the dataset
summary(campaign) #Summarizing data and checking for missing values
str(campaign) # Check the structure of the dataset
anyNA(campaign) # Check for missing values
#campaign <- na.omit(birds)

#Observations:
#There are no missing values


#------------------------------
#Obtain decision tree to classify cases as success = 0 or 1. Obtain 
#Sensitivity/Recall using cut-off value as 0.50 for estimated probabilities.
#------------------------------

#..............................
#Model 1. Decision Tree 
#..............................

#library(dplyr)
#Converting data types (Required for modelling) 
campaign1 <- campaign %>%
  mutate_at(vars(c('Gender','AGE','Success')), ~as.factor(.))

#Double check
str(campaign1)


threshold <- 0.50 #set threshold
set.seed(123) #to use the same data

#Building Model Decision Tree
campaign1_ctree<-partykit::ctree(Success ~ Gender + AGE + Recency_Service + Recency_Product + Bill_Service + 
                       Bill_Product, data = campaign1)


#Visualize the tree
plot(campaign1_ctree,type="simple", gp=gpar(cex=0.6))
print(campaign1_ctree)
#Observations:
#Customers who recently used the service and spent more on service or product
#bills are more likely to respond positively to the campaign.
#On the other hand, customers with low recent activity and low spending tend
#to not respond.
#[14] Recency_Service <= 9: 1 (n = 98, err = 34.7%)
#[17] Bill_Product > 5.15: 1 (n = 21, err = 19.0%)
#Customers in nodes 14 and 17 are predicted to respond positively (Success = 1)
#- confirming that higher service spending is associated with a higher 
#likelihood of success, depending on recency and product spend.
#[10] Bill_Product > 3.33: 1 (n = 8, err = 37.5%)
#Among moderately engaged customers, those who spent more than 3.33 units on 
#products were predicted to respond positively to the campaign.
#However, the relatively high error rate (37.5%) suggests this prediction is
#less reliable — success is possible, but uncertain in this group.


# Obtain ROC curve and AUC for campaign1 data (Decision Tree)
predctree <- predict(campaign1_ctree,campaign1, type="prob")


# Computing AUC value for ROC curve
pred_ctree<-ROCR::prediction(predctree[,2],campaign1$Success)
perf_ctree<-performance(pred_ctree,"tpr","fpr")
plot(perf_ctree, col="orchid", main="ROC Curve, Decision Tree")
abline(0,1, col="blue")


#Checking area under the ROC curve
auc_ctree<-performance(pred_ctree,"auc")
auc_ctree@y.values
#Observations:
# 0.8337641


# Obtain Confusion Matrix for campaign1 data (Decision Tree) 

#Predicted Y for campaign1 data
#Ensure predicted values are factor with same levels as the actual
campaign1$predY_ctree<-factor(ifelse(predctree[,2]>threshold,1,0), levels = c("0", "1"))
campaign1$Success<-factor(campaign1$Success, levels = c("0", "1"))
#Confusion matrix    
confusionMatrix(campaign1$predY_ctree,campaign1$Success,positive="1")
#Observations:
#          Reference
#Prediction   0   1
#         0 462  94
#         1  41  86
#Accuracy : 0.8023 - means the model correctly predicts 80% of the time (very good)
#Sensitivity : 0.4778 - the model correctly identifies 48% of responses (very low)         
#Specificity : 0.9185 - the model correctly identifies 92% of of responses (very good)          

#The overall model accuracy is 80%. The area under ROC curve is 83.38


#..............................
#Model 2. Random Forest 
#..............................

set.seed(123)

#Convert Success to a factor
campaign$Success<-as.factor(campaign$Success)

#Building model Random Forest
campaign_rf<-randomForest(Success ~ Gender + AGE + Recency_Service + Recency_Product + Bill_Service + 
                                   Bill_Product, data = campaign, mtry = 3, ntree =100,importance=TRUE)
campaign_rf
#Observations:
#OOB estimate of  error rate: 21.08% - model misclassifies about 21% of samples
#Confusion matrix:
#    0  1 class.error
#0 449 54   0.1073559
#1  90 90   0.5000000
#Class 0 (No Success): Accuracy: 449 / (449 + 54) = 89.3%
#Class 1 (Success): Accuracy: 90 / (90 + 90) = 50%
#Model predicts Success=1 less accurately, than Success=0 


#Variable Importance Plot
campaign_rf$importance
#Observation:
#Top predictors
#                   MeanDecreaseAccuracy MeanDecreaseGini
#Bill_Service                0.037267901         88.58854
#Bill_Product                0.034467728         65.01014
#Recency_Service             0.045983782         53.86534

#Low importance variables
#                   MeanDecreaseAccuracy MeanDecreaseGini
#AGE                         0.006930269         10.50971
#Gender                      0.000123999          7.41840



#Visualize the tree
varImpPlot(campaign_rf, col="turquoise3")


#Obtain ROC curve and AUC for campaign1 data (Random Forest)
pred_rf <- predict(campaign_rf,campaign, type = "vote", norm.votes = TRUE)

predrf<-ROCR::prediction(pred_rf[,2],campaign$Success)
perfrf<-performance(predrf,"tpr","fpr")
plot(perfrf, col="deeppink", main="ROC Curve (Random Forest)")
abline(0,1, col="blue")

# Area under ROC Curve (AUC)
auc_rf<-performance(predrf,"auc")
auc_rf@y.values
#Observation:
#1 - indicates perfect predictive performance,
#that's often the result of overfitting

#Confusion Matrix for Random Forest Method
campaign$predY_rf<- predict(campaign_rf,campaign,type="response")
confusionMatrix(campaign$predY_rf,campaign$Success,positive="1")

#Observation:
#          Reference
#Prediction   0   1
#         0 503   0
#         1   0 180
                                     
#               Accuracy : 1
#            Sensitivity : 1.0000     
#            Specificity : 1.0000
# The model looks overfitted
#OOB estimate of  error rate is 21.52%, but confusionMatrix shows 0% error
#Train and test data should be used


#------------------------------
#Compare performance of Decision Tree and Random Forest Method
#using area under the ROC curve. 
#------------------------------

# Create data frame of model performance
model_comparison <- data.frame(
  Model = c("Decision Tree", "Random Forest"),
  AUC = c(0.8338, 1),
  Accuracy = c(0.8023, 1),
  Sensitivity = c(0.4778, 1),
  Specificity = c(0.9185, 1)
)

# View table
print(model_comparison)

#Visualize with a Grouped Bar Chart
# Load ggplot2 for visualization
library(ggplot2)
library(tidyr)

# Reshape data to long format
model_comparison_long <- pivot_longer(model_comparison, 
                                      cols = -Model, 
                                      names_to = "Metric", 
                                      values_to = "Score")

# Plot grouped bar chart
ggplot(model_comparison_long, aes(x = Model, y = Score, fill = Metric)) +
  geom_bar(stat = "identity", position = "dodge", width = 0.7, color = "black") +
  labs(title = "Models Performance Comparison",
       x = "Model", y = "Score") +
  scale_fill_brewer(palette = "Set2") +
  theme_minimal() +
  theme(axis.text.x = element_text(angle = 15, hjust = 1))


#Conclusion: 
#The Random Fores model has the best results in every category, but at the same
#time it may overfitting because perfect scores are rare in real data.
#The Decision Tree model performs well with AUC = 0.8338, Accuracy = 0.8023 
#and Specificity = 0.9185, but it has low Sensitivity = 0.4778, meaning
#it misses many positive cases.


#------------------------------
#Implement Neural Network Algorithm and obtain area under the ROC curve.
#------------------------------

#..............................
# Model 3. Neural Networks
#..............................

#Check AGE group
unique(campaign$AGE)
table(campaign$AGE)

#levels(as.factor(campaign1$AGE))

#Create dummy variables for AGE
install.packages("fastDummies")
library(fastDummies) #to create dummy variables
campaign <- dummy_cols(campaign, select_columns = "AGE", remove_first_dummy = TRUE)

#Check to confirm the changes
str(campaign)

#Normalize numeric features functions
normalize <- function(x) {
  return ((x - min(x)) / (max(x) - min(x)))
}

#Normalize numeric columns
campaign$Gender<-as.numeric(as.character(campaign$Gender)) #Ensure it is numeric  
campaign$Gender<-normalize(campaign$Gender)
campaign$Recency_Service<-normalize(campaign$Recency_Service)
campaign$Recency_Product<-normalize(campaign$Recency_Product)
campaign$Bill_Service<-normalize(campaign$Bill_Service)
campaign$Bill_Product<-normalize(campaign$Bill_Product)

#Ensure Success is numeric (0/1) for Neural Network
campaign$Success<-as.numeric(as.character(campaign$Success)) 


#Rename columns to avoid using special character
names(campaign)[names(campaign) == "AGE_<=45"] <- "AGE_45_or_less"
names(campaign)[names(campaign) == "AGE_<=55"] <- "AGE_55_or_less"

#Check column names to confirm the changes
str(campaign)


#Building Neural Network Model
#library(neuralnet) 
set.seed(123)
campaign_nn<-neuralnet(Success ~ Gender + AGE_45_or_less + AGE_55_or_less + Recency_Service +   
                          Recency_Product + Bill_Service + Bill_Product, 
                      data = campaign, hidden=3, err.fct="ce", 
                      linear.output=FALSE, stepmax = 1e6)

#Get neural network outputs
campaign_out <- cbind(campaign_nn$covariate,campaign_nn$net.result[[1]])
dimnames(campaign_out) <- list(NULL, c("Gender", "AGE_45_or_less", "AGE_55_or_less", "Recency_Service", "Recency_Product", "Bill_Service", "Bill_Product", "nn_output"))
head(campaign_out)

#Plot the neural network
plot(campaign_nn)


#Obtain ROC curve and AUC for campaign1 data (Neural Network)
library(ROCR)
# Convert 'out' to data frame
outdf<-as.data.frame(campaign_out)

prednn <- ROCR::prediction(outdf$nn_output, campaign$Success)
perfnn<-performance(prednn,"tpr","fpr")
plot(perfnn, col="deeppink", main="ROC Curve (Neural Network)")
abline(0,1, col="blue")

# Area under ROC Curve (AUC)
auc_nn<-performance(prednn,"auc")
auc_nn@y.values
#Observation:
#0.8826044


#Predicting probabilities
campaign$prednn<-predict(campaign_nn,campaign) 
#Generating Confusion Matrix 
campaign$predY_nn<-ifelse(campaign$prednn>threshold,1,0)
campaign$predY_nn<-as.factor(campaign$predY_nn)# Convert for confusion matrix

confusionMatrix(campaign$predY_nn, as.factor(campaign$Success), positive = "1")
#Observation:
#          Reference
#Prediction   0   1
#         0 471  79
#         1  32 101
#Accuracy :    0.8375
#Sensitivity : 0.5611          
#Specificity : 0.9364
#Conclusion:
#When comparing the Decision Tree and Neural Network models, the Neural Network 
#model shows slightly better results in every category.



