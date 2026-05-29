from pymongo import MongoClient
from datetime import datetime
import os


MONGO_URI = "mongodb://<username>:<password>@cluster0-shard-00-00.abcde.mongodb.net:27017,cluster0-shard-00-01.abcde.mongodb.net:27017,cluster0-shard-00-02.abcde.mongodb.net:27017/SkyWise_Pro?ssl=true&replicaSet=AtlasUpper-shard-0&authSource=admin&retryWrites=true&w=majority"
try:
    client = MongoClient(MONGO_URI)
    db = client['SkyWise_Pro']
    collection = db['flight_logs']
    # Test connection
    client.admin.command('ping')
    print("MongoDB Connected: Logs will be stored in 'flight_logs'")
except Exception as e:
    print(f" MongoDB Connection Failed: {e}. Running in local-only mode.")
    collection = None

def save_prediction(input_data, cluster, prediction):
    if collection is not None:
        try:
            log_entry = {
                "timestamp": datetime.utcnow(),
                "input_features": input_data,
                "cluster_assigned": cluster,
                "predicted_visibility": prediction
            }
            result = collection.insert_one(log_entry)
            return result.inserted_id
        except:
            return "log_error"
    return "local_dev_id"