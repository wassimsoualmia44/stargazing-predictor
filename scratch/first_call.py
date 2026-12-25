import requests 
response = requests.get("https://api.open-meteo.com/v1/forecast?latitude=51.51&longitude=-0.13&hourly=cloud_cover&forecast_days=2")
print(response)