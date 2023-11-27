import pickle
from pathlib import Path
import sys
from tqdm import tqdm

def process_pickle_files(folder_path):
    # Create a subfolder called "opt" if it doesn't exist
    opt_folder = Path(folder_path) / "opt"
    opt_folder.mkdir(parents=True, exist_ok=True)

    # List all pickle files in the specified folder
    pickle_files = [file for file in Path(folder_path).glob("*.pkl")]

    # Create a tqdm progress bar
    progress_bar = tqdm(total=len(pickle_files), desc="Processing Pickle Files")

    for file_path in pickle_files:
        # Load the pickle object
        with file_path.open('rb') as file:
            data = pickle.load(file)

        # Set one field of the object to None (modify this based on your object structure)
        data.log = None

        # Save the modified object to the "opt" subfolder
        opt_file_path = opt_folder / file_path.name
        with opt_file_path.open('wb') as opt_file:
            pickle.dump(data, opt_file)

        # Update the progress bar
        progress_bar.update(1)

    # Close the progress bar
    progress_bar.close()


if __name__ == "__main__":
    # Specify the folder path where the pickle files are located
    folder_path = Path.cwd()

    # Process pickle files in the folder
    process_pickle_files(folder_path)

    print("Processing complete. Exiting.")
    sys.exit()