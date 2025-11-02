from selenium import webdriver
from selenium.webdriver.common.by import By
import time

def test_login_scenarios():
    # Initializing Chrome driver
    driver = webdriver.Chrome()
    driver.get("https://www.facebook.com/login")  
    
    # Testing data
    test_cases = [
        {"username": "correct_user", "password": "correct_pass", "expected": "valid"},
        {"username": "wrong_user", "password": "wrong_pass", "expected": "invalid"},
        {"username": "correct_user", "password": "wrong_pass", "expected": "invalid"},
        {"username": "", "password": "some_pass", "expected": "invalid"}  # Empty username
    ]
    
    for test in test_cases:
        # Finding and clearing input fields
        username_field = driver.find_element(By.ID, "username")  # Updating with actual ID
        password_field = driver.find_element(By.ID, "password")  # Updating with actual ID
        username_field.clear()
        password_field.clear()
        
        # Entering credentials
        username_field.send_keys(test["username"])
        password_field.send_keys(test["password"])
        
        # Click login button
        login_btn = driver.find_element(By.ID, "login-btn")  # Update with actual ID
        login_btn.click()
        
        time.sleep(2)  # Wait for page response
        
        # Checking result
        if test["expected"] == "valid":
            # Verify successful login (check for dashboard element or logout button)
            try:
                driver.find_element(By.ID, "dashboard")  # Update with success indicator
                print(f"✓ PASS: Valid login for user '{test['username']}'")
            except:
                print(f"✗ FAIL: Valid login failed for user '{test['username']}'")
        else:
            # Verify error message appears
            try:
                driver.find_element(By.ID, "error-message")  # Update with error indicator
                print(f"✓ PASS: Invalid login correctly blocked for '{test['username']}'")
            except:
                print(f"✗ FAIL: Invalid login not handled for '{test['username']}'")
    
    driver.quit()

# Runing the test
test_login_scenarios()