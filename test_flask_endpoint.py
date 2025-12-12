import requests
import time

# Wait a moment for the server to fully start
time.sleep(2)

try:
    response = requests.get('http://127.0.0.1:5000/model_accuracy', timeout=30)
    print("Status Code:", response.status_code)
    print("Response:", response.json())
except Exception as e:
    print("Error:", str(e))