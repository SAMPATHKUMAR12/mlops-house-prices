from fastapi.testclient import TestClient         #imports a tool that sends requests to our API without starting a server

from app.main import app                     #imports the API that was built in main.py , This also loads the model

client = TestClient(app)                        #creates the test client connected to our API


#Setup
HOUSE = {                         #is one valid house that the tests can share, so we don't repeat it.
    "median_income": 5.0,
    "house_age": 20,
    "average_rooms": 6,
    "average_occupancy": 3,
    "latitude": 34.05,
    "longitude": -118.25,
}

#Test 1: the health check
def test_health():                       #is a test because its name starts with test_. That is how pytest finds it
    response = client.get("/health")       #sends a GET request and stores the reply in response
    assert response.status_code == 200        #means "this must be true". If it isn't, the test fails. 200 is the code for success


#Test 2: a valid prediction
def test_predict_returns_a_price():
    response = client.post("/predict", json=HOUSE)            #sends the house as JSON, like you did on the docs page.
    assert response.status_code == 200
    assert response.json()["predicted_price_usd"] > 0   #reads the price from the reply and checks that it is positive. We don't check an exact price, because it can change when we retrain the model


#Test 3: bad input is rejected
def test_predict_rejects_bad_input():
    response = client.post("/predict", json={**HOUSE, "median_income": -5})    #copies HOUSE and replaces only the income with an invalid value
    assert response.status_code == 422                                    #checks that the API refuses it. Here the test passes when the request is rejected.