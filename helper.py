from openai.embeddings_utils import get_embedding, distances_from_embeddings
from config.constants import EMBEDDING_MODEL_NAME
import ast

def get_rows_sorted_by_relevance(question, df):
    """
    Function that takes in a question string and a dataframe containing
    rows of text and associated embeddings, and returns that dataframe
    sorted from least to most relevant for that question
    """

    # Get embeddings for the question text
    question_embeddings = get_embedding(question, engine=EMBEDDING_MODEL_NAME)

    # Make a copy of the dataframe and add a "distances" column containing
    # the cosine distances between each row's embeddings and the
    # embeddings of the question
    df_copy = df.copy()
    distances_column_name = "distances"
    
    df_copy["embeddings"] = df_copy["embeddings"].apply(lambda x: ast.literal_eval(x))

    df_copy[distances_column_name] = distances_from_embeddings(
        question_embeddings,
        df_copy["embeddings"].values,
        distance_metric="cosine"
    )

    # Sort the copied dataframe by the distances and return it
    # (shorter distance = more relevant so we sort in ascending order)
    df_copy.sort_values(distances_column_name, ascending=True, inplace=True)
    return df_copy