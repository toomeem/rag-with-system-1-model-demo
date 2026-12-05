import json
import random

from dotenv import load_dotenv


# def upload_batch_file(client, file_path):
#     batch_input_file = client.files.create(
#         file=open(file_path, "rb"), purpose="batch"
#     )
#     return batch_input_file
#
#
# def create_batch(client, batch_input_file):
#     batch = client.batches.create(
#         input_file_id=batch_input_file.id,
#         endpoint="/v1/embeddings",
#         completion_window="24h",
#     )
#     return batch
#
#
# def save_batch_data_to_file(batch, output_file_path="batches.json"):
#     batch_data = {
#         "batch_id": batch.id,
#         "status": batch.status,
#         "created_at": batch.created_at,
#         "input_file_id": batch.input_file_id,
#         "output_file_id": batch.output_file_id,
#     }
#     with open(output_file_path, "w") as f:
#         json.dump(batch_data, f, indent=4)
#
#
# def create_request_json(input_text, model="text-embedding-3-small"):
#     request_data = {
#         "custom_id": random.random(),
#         "method": "POST",
#         "url": "/v1/embeddings",
#         "body": {
#             "model": model,
#             "input": input_text,
#             "batch": True
#         }
#     }
#     return request_data


def get_embedding(client, input_text, model="text-embedding-3-small"):
    response = client.embeddings.create(
        model=model,
        input=input_text
    )
    return response.data[0].embedding
