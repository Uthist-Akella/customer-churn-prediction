# Import the component classes with the corrected filenames
from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.components.model_trainer import ModelTrainer

class TrainPipeline:
    def main(self):
        """
        This is the main method that runs the entire training pipeline.
        """
        print("--- PIPELINE HAS STARTED ---") # <-- ADD THIS LINE
        try:
            # 1. Data Ingestion
            ingestion = DataIngestion()
            raw_df = ingestion.initiate_data_ingestion()

            # 2. Data Transformation
            if raw_df is not None:
                transformation = DataTransformation()
                train_arr, test_arr, _ = transformation.initiate_data_transformation(raw_df)

                # 3. Model Training
                trainer = ModelTrainer()
                trainer.initiate_model_training(train_arr, test_arr)
            else:
                print("Data Ingestion failed, stopping pipeline.")

        except Exception as e:
            print(f"An error occurred in the training pipeline: {e}")
            raise e

# This block makes the script executable
if __name__ == "__main__":
    pipeline = TrainPipeline()
    pipeline.main()