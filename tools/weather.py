import os
from dotenv import load_dotenv
import requests
def get_weather(location:str)->dict:
    """Use this tool to fetch current weather from weather API"""
    load_dotenv()
    WEATHER_API_KEY = os.getenv("WEATHER_API_KEY")
    if not WEATHER_API_KEY:
        raise Exception("Weather API key not set")
    base_url = "http://api.weatherapi.com/v1/current.json"
    params = {"key": WEATHER_API_KEY,"q": location}
    response = requests.get(base_url, params=params)
    if response.status_code != 200:
        raise Exception("Weather API request failed")
    data = response.json()
    return {
        "location": data["location"]["name"],
        "region": data["location"]["region"],
        "country": data["location"]["country"],
        "temperature_c": data["current"]["temp_c"],
        "condition": data["current"]["condition"]["text"],
        "wind_kph": data["current"]["wind_kph"],
        "humidity": data["current"]["humidity"]
    }








