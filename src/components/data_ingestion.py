import os
import sys
import pandas as pd

class DataIngestion:
    def __init__(self):
        # This is where you could define paths for saving files later
        pass

    def initiate_data_ingestion(self):
        """
        This function is responsible for reading the dataset.
        """
        print("Starting the data ingestion process...")
        try:
            # The path is constructed assuming you run the script from the root of your project folder
            df = pd.read_csv('data/Telco-Customer-Churn.csv')
            print("Data ingestion completed successfully.")
            
            return df

        except FileNotFoundError:
            print("Error: The file 'data/Telco-Customer-Churn.csv' was not found. Please ensure the file exists in the 'data' folder.")
            return None
        except Exception as e:
            print(f"An unexpected error occurred: {e}")
            raise e

# This block allows you to test this script by running it directly
if __name__ == "__main__":
    ingestion = DataIngestion()
    dataframe = ingestion.initiate_data_ingestion()
    if dataframe is not None:
        print("Script ran successfully. Here are the first 5 rows of the data:")
        print(dataframe.head())