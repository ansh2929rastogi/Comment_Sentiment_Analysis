import pandas as pd # LOADING THE DATA SET TO SEE BASIC DETAILS
import os

def load_data(path):
    # If the path is relative, make it relative to the project root (parent of 'src')
    if not os.path.isabs(path):
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        path = os.path.join(base_dir, path)
    
    df = pd.read_csv(path)
    return df

if __name__ == "__main__":
    df = load_data("Data/Reviews.csv")
    print(df.head())
    print("\nShape:", df.shape)