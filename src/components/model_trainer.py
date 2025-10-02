import os
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.metrics import accuracy_score, classification_report

from src.utils import save_object

class ModelTrainer:
    def __init__(self):
        self.trained_model_path = os.path.join('artifacts', 'model.pkl')

    def initiate_model_training(self, train_array, test_array):
        """
        This function initiates the model training process.
        """
        try:
            print("Splitting training and testing data...")
            X_train, y_train, X_test, y_test = (
                train_array[:, :-1],
                train_array[:, -1],
                test_array[:, :-1],
                test_array[:, -1]
            )
            
            # Define the models from your notebook
            models = {
                "Decision Tree": DecisionTreeClassifier(max_depth=6),
                "Random Forest": RandomForestClassifier(n_estimators=100, random_state=101),
                "AdaBoost": AdaBoostClassifier(random_state=101)
            }
            
            # Evaluate models to find the best one
            best_model_name = ""
            best_model_score = 0
            
            for name, model in models.items():
                model.fit(X_train, y_train)
                preds = model.predict(X_test)
                score = accuracy_score(y_test, preds)
                print(f"Model: {name}, Accuracy: {score:.4f}")

                if score > best_model_score:
                    best_model_score = score
                    best_model_name = name

            best_model = models[best_model_name]
            
            print(f"\nBest Model Found: {best_model_name} with Accuracy: {best_model_score:.4f}")
            
            # Save the best model
            save_object(
                file_path=self.trained_model_path,
                obj=best_model
            )
            print(f"Best model saved to {self.trained_model_path}")

        except Exception as e:
            print(f"An error occurred during model training: {e}")
            raise e