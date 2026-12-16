
import pandas as pd


def load_csv(file_path):
    """
    Load a CSV file and return a pandas DataFrame.
    """

    try:
        df = pd.read_csv(file_path)

        if df.empty:
            raise ValueError("The uploaded CSV file is empty.")

        return df

    except FileNotFoundError:
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    except pd.errors.ParserError as error:
        raise ValueError(
            f"Unable to parse CSV file: {error}"
        )

    except UnicodeDecodeError:
        try:
            df = pd.read_csv(file_path, encoding="latin1")

            if df.empty:
                raise ValueError("The uploaded CSV file is empty.")

            return df

        except Exception as error:
            raise ValueError(
                f"Unable to decode CSV file: {error}"
            )
